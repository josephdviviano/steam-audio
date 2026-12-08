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

#include "hybrid_reverb_estimator.h"

#include "array_math.h"
#include "profiler.h"
#include "propagation_medium.h"
#include "reconstructor.h"
#include "sh.h"

namespace ipl {

// --------------------------------------------------------------------------------------------------------------------
// HybridReverbEstimator
// --------------------------------------------------------------------------------------------------------------------

HybridReverbEstimator::HybridReverbEstimator(float maxDuration,
                                             int samplingRate,
                                             int frameSize,
                                             int maxOrder)
    : mMaxDuration(maxDuration)
    , mSamplingRate(samplingRate)
    , mFrameSize(frameSize)
    , mGainEffect(AudioSettings{samplingRate, frameSize})
    , mEQEffect(AudioSettings{samplingRate, frameSize})
    , mReverbEffect(AudioSettings{samplingRate, frameSize}, SphericalHarmonics::numCoeffsForOrder(maxOrder))
    , mTempFrame(2, frameSize)
    , mReverbFrame(std::min(SphericalHarmonics::numCoeffsForOrder(maxOrder), ReverbEffect::kMaxOutputs), frameSize)
    , mReverbIR(std::min(SphericalHarmonics::numCoeffsForOrder(maxOrder), ReverbEffect::kMaxOutputs),
                static_cast<int>(ceilf(maxDuration * samplingRate)))
    , mBandTemp(static_cast<int>(ceilf(maxDuration * samplingRate)))
{
    IIR filters[Bands::kNumBands];
    IIR::bandFilters(filters, samplingRate);
    for (auto i = 0; i < Bands::kNumBands; ++i)
    {
        mBandpassFilters[i].setFilter(filters[i]);
    }
}

float HybridReverbEstimator::calcRelativeEDC(const float* ir,
                                             int numSamples,
                                             int cutoffSample)
{
    auto sum = 0.0f;
    auto cutoffSum = 0.0f;
    for (auto i = numSamples - 1; i >= 0; --i)
    {
        sum += ir[i] * ir[i];
        if (i == cutoffSample)
        {
            cutoffSum = sum;
        }
    }

    return (sum == 0.0f) ? 0.0f : cutoffSum / sum;
}

void HybridReverbEstimator::estimateHybridEQFromIR(const ImpulseResponse& ir,
                                                   float transitionTime,
                                                   float overlapFraction,
                                                   int samplingRate,
                                                   float* bandIR,
                                                   float* eq)
{
#if defined(IPL_ENABLE_OCTAVE_BANDS)
    // todo: update white noise norms
    float whiteNoiseNorm[Bands::kNumBands];
    for (auto i = 0; i < Bands::kNumBands; ++i)
    {
        whiteNoiseNorm[i] = 1.0f;
    }
#else
    float whiteNoiseNorm[Bands::kNumBands] = {0.984652f, 0.996133f, 1.000000f};
#endif

    auto cutoffSample = static_cast<int>(floorf((1.0f - overlapFraction) * transitionTime * samplingRate));

    // Assume the default air absorption model when estimating hybrid reverb EQ directly from an IR.
    AirAbsorptionModel airAbsorption;

    for (auto i = 0; i < Bands::kNumBands; ++i)
    {
        mBandpassFilters[i].reset();
        mBandpassFilters[i].apply(ir.numSamples(), ir[0], bandIR);

        eq[i] = calcRelativeEDC(bandIR, ir.numSamples(), cutoffSample);
    }

    for (int i = 0; i < Bands::kNumBands; ++i)
    {
        eq[i] *= 1.0f / whiteNoiseNorm[i];
    }

    for (int i = 0; i < Bands::kNumBands; ++i)
    {
        eq[i] = sqrtf(eq[i]);
    }
}

void HybridReverbEstimator::estimate(const EnergyField* energyField,
                                     const Reverb& reverb,
                                     ImpulseResponse& impulseResponse,
                                     float transitionTime,
                                     float overlapFraction,
                                     int order,
                                     float* eqCoeffs,
                                     int& delay)
{
    PROFILE_FUNCTION();

    auto numChannels = SphericalHarmonics::numCoeffsForOrder(order);

    // If the transition time is greater than the length of the IR, clamp it.
    auto transitionTimeInSamples = static_cast<int>(ceilf(transitionTime * mSamplingRate));
    if (transitionTimeInSamples >= impulseResponse.numSamples())
    {
        transitionTimeInSamples = impulseResponse.numSamples() - 1;
        transitionTime = static_cast<float>(transitionTimeInSamples) / mSamplingRate;
    }

    if (energyField)
    {
        auto cutoffBin = static_cast<int>(ceilf(((1.0f - overlapFraction) * transitionTime) / EnergyField::kBinDuration));
        for (auto i = 0; i < Bands::kNumBands; ++i)
        {
            eqCoeffs[i] = sqrtf(4.0f * Math::kPi * (*energyField)[0][i][cutoffBin]);
        }
    }
    else
    {
        estimateHybridEQFromIR(impulseResponse, transitionTime, overlapFraction, mSamplingRate, mReverbIR[0], eqCoeffs);
    }

    transitionTimeInSamples = static_cast<int>(ceilf(transitionTime * mSamplingRate));
    auto rampStart = static_cast<int>((1.0f - overlapFraction) * transitionTimeInSamples);
    auto rampEnd = transitionTimeInSamples;
    auto numTransitionSamples = rampEnd - rampStart;

    if (numTransitionSamples > 0)
    {
        matchReverbLevel(impulseResponse[0], rampStart, numTransitionSamples, reverb.reverbTimes, eqCoeffs);
    }

    calcReverbIR(numTransitionSamples, eqCoeffs, reverb.reverbTimes);

    for (auto i = rampStart; i < rampEnd; ++i)
    {
        auto alpha = static_cast<float>(rampEnd - i) / static_cast<float>(rampEnd - rampStart);
        for (auto j = 0; j < numChannels; ++j)
        {
            impulseResponse[j][i] *= sqrtf(alpha);
        }
    }

    // Each channel of the parametric reverb starts in the channel of the impulse response that it continues.
    auto numReverbChannels = std::min(numChannels, static_cast<int>(mReverbIR.size(0)));
    for (auto i = rampStart; i < rampEnd; ++i)
    {
        auto alpha = static_cast<float>(rampEnd - i) / static_cast<float>(rampEnd - rampStart);
        for (auto j = 0; j < numReverbChannels; ++j)
        {
            impulseResponse[j][i] -= (1.0f - sqrtf(1.0f - alpha)) * mReverbIR[j][i - rampStart];
        }
    }

    for (auto i = 0; i < numChannels; ++i)
    {
        for (auto j = rampEnd; j < impulseResponse.numSamples(); ++j)
        {
            impulseResponse[i][j] = 0.0f;
        }
    }

    delay = estimateDelay(transitionTime, overlapFraction);
}

// Scales the EQ so that, in each band, the parametric reverb starts at the level of the impulse response it replaces.
// The parametric reverb is fitted after its longest loop, where every delay line has fed its output, and its level is
// extrapolated back to its start.
void HybridReverbEstimator::matchReverbLevel(const float* ir,
                                             int rampStart,
                                             int numRampSamples,
                                             const float* reverbTimes,
                                             float* eqCoeffs)
{
    auto diffuseStart = mReverbEffect.maxLoopDelay();
    auto numSamples = std::min(diffuseStart + numRampSamples, static_cast<int>(mReverbIR.size(1)));
    if (numSamples <= diffuseStart)
        return;

    calcReverbIR(numSamples, eqCoeffs, reverbTimes);

    for (auto i = 0; i < Bands::kNumBands; ++i)
    {
        auto irLevel = 0.0f;
        auto reverbLevel = 0.0f;
        if (calcBandLevel(i, ir, rampStart, numRampSamples, rampStart, irLevel) &&
            calcBandLevel(i, mReverbIR[0], diffuseStart, numSamples - diffuseStart, 0, reverbLevel))
        {
            eqCoeffs[i] *= expf(0.5f * (irLevel - reverbLevel));
        }
    }
}

// Fits a line to the log power of one band, in bins over a window, and returns its value at the origin sample.
bool HybridReverbEstimator::calcBandLevel(int band,
                                          const float* signal,
                                          int windowStart,
                                          int windowSize,
                                          int origin,
                                          float& logPower)
{
    mBandpassFilters[band].reset();
    mBandpassFilters[band].apply(windowStart + windowSize, signal, mBandTemp.data());

    auto numSamplesPerBin = static_cast<int>(ceilf(EnergyField::kBinDuration * mSamplingRate));
    auto n = 0;
    auto sumX = 0.0;
    auto sumY = 0.0;
    auto sumXX = 0.0;
    auto sumXY = 0.0;
    for (auto binStart = windowStart; binStart + numSamplesPerBin <= windowStart + windowSize; binStart += numSamplesPerBin)
    {
        auto power = 0.0;
        for (auto j = binStart; j < binStart + numSamplesPerBin; ++j)
        {
            power += mBandTemp[j] * mBandTemp[j];
        }
        if (power <= 0.0)
            continue;

        auto x = (binStart + 0.5 * numSamplesPerBin - origin) / mSamplingRate;
        auto y = log(power / numSamplesPerBin);
        sumX += x;
        sumY += y;
        sumXX += x * x;
        sumXY += x * y;
        ++n;
    }

    auto variance = n * sumXX - sumX * sumX;
    if (n < 2 || variance <= 0.0)
        return false;

    auto slope = (n * sumXY - sumX * sumY) / variance;
    logPower = static_cast<float>((sumY - slope * sumX) / n);
    return true;
}

int HybridReverbEstimator::estimateDelay(float transitionTime, float overlapFraction)
{
    return std::max(0, static_cast<int>(floorf((1.0f - overlapFraction) * transitionTime * mSamplingRate)));
}

void HybridReverbEstimator::calcReverbIR(int numSamples,
                                         const float* eqCoeffs,
                                         const float* reverbTimes)
{
    PROFILE_FUNCTION();

    mReverbIR.zero();

    mEQEffect.reset();
    mReverbEffect.reset();

    auto numFrames = numSamples / mFrameSize;
    if (numSamples % mFrameSize != 0)
    {
        ++numFrames;
    }

    float _eqCoeffs[Bands::kNumBands];
    for (auto i = 0; i < Bands::kNumBands; ++i)
    {
        _eqCoeffs[i] = eqCoeffs[i];
    }

    auto overallGain = 16.0f * linearReconstructionScale(mSamplingRate) * SphericalHarmonics::evaluate(0, 0, Vector3f{});
    EQEffect::normalizeGains(_eqCoeffs, overallGain);

    Reverb reverb;
    for (auto i = 0; i < Bands::kNumBands; ++i)
    {
        reverb.reverbTimes[i] = reverbTimes[i];
    }

    AudioBuffer temp(2, mFrameSize, mTempFrame.data());
    AudioBuffer temp0(temp, 0);
    AudioBuffer temp1(temp, 1);
    AudioBuffer reverbFrame(static_cast<int>(mReverbFrame.size(0)), mFrameSize, mReverbFrame.data());

    auto numSamplesLeft = numSamples;
    for (auto i = 0; i < numFrames; ++i)
    {
        memset(mTempFrame[0], 0, mFrameSize * sizeof(float));
        if (i == 0)
        {
            mTempFrame[0][0] = 1.0f;
        }

        EQEffectParams eqParams{};
        eqParams.gains = _eqCoeffs;

        mEQEffect.apply(eqParams, temp0, temp1);

        ArrayMath::scale(mFrameSize, mTempFrame[1], overallGain, mTempFrame[1]);

        ReverbEffectParams reverbParams{};
        reverbParams.reverb = &reverb;

        mReverbEffect.apply(reverbParams, temp1, reverbFrame);

        auto numSamplesToCopy = std::min(mFrameSize, numSamplesLeft);
        numSamplesLeft -= numSamplesToCopy;

        for (auto j = 0; j < static_cast<int>(mReverbIR.size(0)); ++j)
        {
            memcpy(&mReverbIR[j][i * mFrameSize], mReverbFrame[j], numSamplesToCopy * sizeof(float));
        }
    }
}

}
