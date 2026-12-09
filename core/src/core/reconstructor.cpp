//
// Copyright 2017-2023 Valve Corporation.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//

#include "reconstructor.h"

#include <cstring>
#include <random>

#include "array_math.h"
#include "log.h"
#include "math_functions.h"
#include "profiler.h"
#include "propagation_medium.h"
#include "sh.h"

namespace ipl {

// --------------------------------------------------------------------------------------------------------------------
// IReconstructor
// --------------------------------------------------------------------------------------------------------------------

const float IReconstructor::kEnergyThreshold = 1e-7f;
const float IReconstructor::kMinVariance = 1e-5f;


// --------------------------------------------------------------------------------------------------------------------
// Reconstructor
// --------------------------------------------------------------------------------------------------------------------

Reconstructor::Reconstructor(float maxDuration,
                             int maxOrder,
                             int samplingRate)
    : mMaxDuration(maxDuration)
    , mMaxOrder(maxOrder)
    , mSamplingRate(samplingRate)
    , mWhiteNoise(1 + SphericalHarmonics::numCoeffsForOrder(maxOrder), Bands::kNumBands, static_cast<int>(ceilf(maxDuration * samplingRate)))
    , mBandIRs(Bands::kNumBands, static_cast<int>(ceilf(maxDuration * samplingRate)))
{
    // One generator for all noises, so that each band gets its own noise. Noise 0 is shared by all channels; noise
    // i + 1 belongs to channel i.
    std::default_random_engine randomGenerator;
    std::uniform_real_distribution<float> uniformDistribution(-1.0f, 1.0f);

    for (auto i = 0u; i < mWhiteNoise.size(0); ++i)
    {
        for (auto j = 0; j < Bands::kNumBands; ++j)
        {
            for (auto k = 0u; k < mWhiteNoise.size(2); ++k)
            {
                mWhiteNoise[i][j][k] = uniformDistribution(randomGenerator);
            }
        }
    }

    // Each band passes through 4th-order Butterworth filters at its edges: a high-pass at its lower edge and a low-pass
    // at its upper edge, two sections each.
    for (auto i = 0; i < Bands::kNumBands; ++i)
    {
        mNumBandSections[i] = 0;
        for (auto q : kButterworthOrder4Q)
        {
            IIR section{};
            if (i > 0)
            {
                section.m_iir2 = IIR2::highPass(Bands::kLowCutoffFrequencies[i], q, samplingRate);
                mBandSections[i][mNumBandSections[i]++].setFilter(section);
            }

            if (i < Bands::kNumBands - 1)
            {
                section.m_iir2 = IIR2::lowPass(Bands::kHighCutoffFrequencies[i], q, samplingRate);
                mBandSections[i][mNumBandSections[i]++].setFilter(section);
            }
        }
    }
}

// The field of one bin is a plane wave from the direction of its first-order moment, plus a diffuse remainder. The
// plane wave carries the fraction of the energy given by the length of the moment, relative to that of a plane wave.
// It reaches every channel with the shared noise, at the gain of its direction. The diffuse remainder reaches each
// channel with the same energy and with the channel's own noise (V. Pulkki, "Spatial Sound Reproduction with
// Directional Audio Coding", J. Audio Eng. Soc. 55(6), 2007).
void Reconstructor::calcLinearGains(const EnergyField& energyField,
                                    int numChannels,
                                    int channel,
                                    int band,
                                    int bin,
                                    float& sharedGain,
                                    float& ownGain)
{
    sharedGain = 0.0f;
    ownGain = 0.0f;

    // The gains hold for any positive energy, however small.
    auto omni = energyField[0][band][bin];
    if (omni <= 0.0f)
        return;

    auto gain = sqrtf(omni / sqrtf(4.0f * Math::kPi));

    // For a plane wave, each first-order coefficient is sqrt(3) times the omni coefficient times a direction cosine.
    auto directionalFraction = 1.0f;
    if (numChannels >= 4)
    {
        auto moment = sqrtf(energyField[1][band][bin] * energyField[1][band][bin] +
                            energyField[2][band][bin] * energyField[2][band][bin] +
                            energyField[3][band][bin] * energyField[3][band][bin]);

        directionalFraction = std::min(moment / (sqrtf(3.0f) * omni), 1.0f);
    }

    ownGain = sqrtf(1.0f - directionalFraction) * gain;

    if (channel == 0)
    {
        sharedGain = sqrtf(directionalFraction) * gain;
    }
    else if (directionalFraction > 0.0f)
    {
        sharedGain = (energyField[channel][band][bin] / omni) * gain / sqrtf(directionalFraction);
    }
}

float linearReconstructionScale(int samplingRate)
{
    auto numSamplesPerBin = static_cast<int>(ceilf(EnergyField::kBinDuration * samplingRate));
    // Unscaled, every sample of a bin carries the bin's energy, so a bin of N samples of noise (variance 1/3) holds
    // N / 3 times that energy. The field is in intensity units, 1 / (4 pi d^2) for a unit source, while the direct
    // path is 1 / d^2: the impulse response needs 4 pi times the field's energy. So scale^2 = 4 pi / (N / 3).
    return sqrtf(12.0f * Math::kPi / static_cast<float>(numSamplesPerBin));
}

float hybridTailGain(int samplingRate, int loopDelaySum)
{
    auto numSamplesPerBin = static_cast<int>(ceilf(EnergyField::kBinDuration * samplingRate));
    return sqrtf(sqrtf(4.0f * Math::kPi) * static_cast<float>(loopDelaySum) / static_cast<float>(numSamplesPerBin));
}

void Reconstructor::reconstruct(int numIRs,
                                const EnergyField* const* energyFields,
                                const float* const* distanceAttenuationCorrectionCurves,
                                const AirAbsorptionModel* airAbsorptionModels,
                                ImpulseResponse* const* impulseResponses,
                                ReconstructionType type,
                                float duration,
                                int order)
{
    PROFILE_FUNCTION();

    for (auto i = 0; i < numIRs; ++i)
    {
        const auto& energyField = *energyFields[i];
        auto& impulseResponse = *impulseResponses[i];

        auto numChannels = SphericalHarmonics::numCoeffsForOrder(order);
        auto numSamples = static_cast<int>(ceilf(duration * mSamplingRate));

        numChannels = std::min({ energyField.numChannels(), impulseResponse.numChannels(), numChannels });
        auto numSamplesPerBin = static_cast<int>(ceilf(EnergyField::kBinDuration * mSamplingRate));
        numSamples = std::min({ impulseResponse.numSamples(), numSamples });
        auto numBins = std::min({ energyField.numBins(), static_cast<int>(ceilf(static_cast<float>(numSamples) / static_cast<float>(numSamplesPerBin))) });
        auto linearScale = linearReconstructionScale(mSamplingRate);

        impulseResponses[i]->reset();

        for (auto iChannel = 0; iChannel < numChannels; ++iChannel)
        {
            for (auto iBand = 0; iBand < Bands::kNumBands; ++iBand)
            {
                for (auto iBin = 0; iBin < numBins; ++iBin)
                {
                    auto numBinSamples = std::min(numSamplesPerBin, numSamples - iBin * numSamplesPerBin);
                    auto normalization = 1.0f;

                    if (type == ReconstructionType::Linear)
                    {
                        auto sharedGain = 0.0f;
                        auto ownGain = 0.0f;
                        calcLinearGains(energyField, numChannels, iChannel, iBand, iBin, sharedGain, ownGain);

                        auto prevSharedGain = sharedGain;
                        auto prevOwnGain = ownGain;
                        if (iBin > 0)
                        {
                            calcLinearGains(energyField, numChannels, iChannel, iBand, iBin - 1, prevSharedGain, prevOwnGain);
                        }

                        const auto* sharedNoise = mWhiteNoise[0][iBand];
                        const auto* ownNoise = mWhiteNoise[iChannel + 1][iBand];

                        for (auto iBinSample = 0, iSample = iBin * numSamplesPerBin; iBinSample < numBinSamples; ++iBinSample, ++iSample)
                        {
                            auto weight = static_cast<float>(iBinSample) / static_cast<float>(numSamplesPerBin);
                            auto sampleSharedGain = (1.0f - weight) * prevSharedGain + weight * sharedGain;
                            auto sampleOwnGain = (1.0f - weight) * prevOwnGain + weight * ownGain;

                            mBandIRs[iBand][iSample] = sampleSharedGain * sharedNoise[iSample] + sampleOwnGain * ownNoise[iSample];
                        }

                        normalization = linearScale;
                    }
                    else if (type == ReconstructionType::Gaussian)
                    {
                        if (fabsf(energyField[iChannel][iBand][iBin]) < kEnergyThreshold || fabsf(energyField[0][iBand][iBin]) < kEnergyThreshold)
                            continue;

                        auto tMean = ((iBin + 0.5f) * numSamplesPerBin) / mSamplingRate;
                        auto tVariance = kMinVariance;

                        auto iSample = iBin * numSamplesPerBin;

                        auto t = iSample / static_cast<float>(mSamplingRate);
                        auto dt = 1.0f / mSamplingRate;
                        auto g = expf(-((t - tMean) * (t - tMean)) / (2.0f * tVariance));
                        auto dg = expf(-(dt * ((2.0f * (t - tMean)) + dt)) / (2.0f * tVariance));
                        auto ddg = expf(-(dt * dt) / tVariance);

                        for (auto iBinSample = 0; iBinSample < numBinSamples; ++iBinSample, ++iSample)
                        {
                            mBandIRs[iBand][iSample] = g * mWhiteNoise[0][iBand][iSample];

                            g *= dg;
                            dg *= ddg;
                        }

                        normalization = energyField[iChannel][iBand][iBin] / sqrtf(energyField[0][iBand][iBin] * sqrtf(4.0f * Math::kPi));
                        assert(Math::isFinite(normalization));
                    }

                    // The air absorption model gives an amplitude gain.
                    normalization *= airAbsorptionModels[i].evaluate(PropagationMedium::kSpeedOfSound * ((iBin + 0.5f) * numSamplesPerBin * (1.0f / mSamplingRate)), iBand);

                    auto iSample = iBin * numSamplesPerBin;
                    ArrayMath::scale(numBinSamples, &mBandIRs[iBand][iSample], normalization, &mBandIRs[iBand][iSample]);
                }
            }

            for (auto iBand = 0; iBand < Bands::kNumBands; ++iBand)
            {
                for (auto k = 0; k < mNumBandSections[iBand]; ++k)
                {
                    mBandSections[iBand][k].reset();
                    mBandSections[iBand][k].apply(numSamples, mBandIRs[iBand], mBandIRs[iBand]);
                }
            }

            memcpy(impulseResponse[iChannel], mBandIRs[0], numSamples * sizeof(float));
            for (auto iBand = 1; iBand < Bands::kNumBands; ++iBand)
            {
                ArrayMath::add(numSamples, impulseResponse[iChannel], mBandIRs[iBand], impulseResponse[iChannel]);
            }

            if (distanceAttenuationCorrectionCurves[i])
            {
                ArrayMath::multiply(numSamples, impulseResponse[iChannel], distanceAttenuationCorrectionCurves[i], impulseResponse[iChannel]);
            }
        }
    }
}

}
