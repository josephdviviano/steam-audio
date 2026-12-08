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

#include "reverb_effect.h"

#include <algorithm>
#include <bitset>
#include <random>

#include "array_math.h"
#include "delay.h"
#include "profiler.h"
#include "context.h"

namespace ipl {

// --------------------------------------------------------------------------------------------------------------------
// ReverbEffect
// --------------------------------------------------------------------------------------------------------------------

constexpr int ReverbEffect::kMaxOutputs;

ReverbEffect::ReverbEffect(const AudioSettings& audioSettings,
                           int numOutputs,
                           bool toneCorrection)
    : mSamplingRate(audioSettings.samplingRate)
    , mFrameSize(audioSettings.frameSize)
    , mNumOutputs(std::min(std::max(numOutputs, 1), kMaxOutputs))
    , mCorrectsTone(toneCorrection)
{
#if defined(IPL_ENABLE_FLOAT8)
    mApplyDispatch = (gSIMDLevel() >= SIMDLevel::AVX) ? &ReverbEffect::apply_float8 : &ReverbEffect::apply_float4;
    mTailDispatch = (gSIMDLevel() >= SIMDLevel::AVX) ? &ReverbEffect::tail_float8 : &ReverbEffect::tail_float4;
#else
    mApplyDispatch = &ReverbEffect::apply_float4;
    mTailDispatch = &ReverbEffect::tail_float4;
#endif

    calcDelaysForReverbTime(10.0f);
    calcBandGainSolver();
    for (auto i = 0; i < kNumDelays; ++i)
    {
        mDelayLines[i].resize(mDelayValues[i], audioSettings.frameSize);
    }

    int const allpassDelays[kNumAllpasses] = {225, 341, 441, 556};
    for (auto i = 0; i < mNumOutputs; ++i)
    {
        for (auto j = 0; j < kNumAllpasses; ++j)
        {
            mAllpass[i][j].resize(allpassDelays[j], 0.5f, 0);
        }
    }

    mXOld.resize(kNumDelays, audioSettings.frameSize);
    mXNew.resize(kNumDelays, audioSettings.frameSize);

    reset();
}

void ReverbEffect::reset()
{
    for (auto i = 0; i < kNumDelays; ++i)
    {
        mDelayLines[i].reset();
    }

    for (auto i = 0; i < kNumDelays; ++i)
    {
        for (auto j = 0; j < Bands::kNumBands; ++j)
        {
            for (auto k = 0; k < 2; ++k)
            {
                mAbsorptive[i][j][k].reset();
            }
        }
    }

    for (auto i = 0; i < mNumOutputs; ++i)
    {
        for (auto j = 0; j < kNumAllpasses; ++j)
        {
            mAllpass[i][j].reset();
        }

        for (auto j = 0; j < Bands::kNumBands; ++j)
        {
            for (auto k = 0; k < 2; ++k)
            {
                mToneCorrection[i][j][k].reset();
            }
        }
    }

    mCurrent = 0;
    mIsFirstFrame = true;

    for (auto i = 0; i < Bands::kNumBands; ++i)
    {
        mPrevReverb.reverbTimes[i] = 0.1f;
    }

    mNumTailFramesRemaining = 0;
}

AudioEffectState ReverbEffect::apply(const ReverbEffectParams& params,
                                     const AudioBuffer& in,
                                     AudioBuffer& out)
{
    assert(in.numSamples() == out.numSamples());
    assert(in.numChannels() == 1);

    out.makeSilent();

    (this->*mApplyDispatch)(params.reverb->reverbTimes, in[0], out.data(), std::min(mNumOutputs, out.numChannels()));

    if (params.reverb)
    {
        memcpy(&mPrevReverb, params.reverb, sizeof(Reverb));
    }

    const auto* reverbTimes = params.reverb->reverbTimes;

    auto maxReverbTime = 0.0f;
    for (auto i = 0; i < Bands::kNumBands; ++i)
    {
        maxReverbTime = std::max(maxReverbTime, reverbTimes[i]);
    }

    mNumTailFramesRemaining = 2 * static_cast<int>(ceilf((maxReverbTime * mSamplingRate) / mFrameSize)); // fixme: why 2x?

    return (mNumTailFramesRemaining > 0) ? AudioEffectState::TailRemaining : AudioEffectState::TailComplete;
}

AudioEffectState ReverbEffect::tailApply(const AudioBuffer& in, AudioBuffer& out)
{
    ReverbEffectParams prevParams{};
    prevParams.reverb = &mPrevReverb;

    return apply(prevParams, in, out);
}

AudioEffectState ReverbEffect::tail(AudioBuffer& out)
{
    out.makeSilent();

    (this->*mTailDispatch)(out.data(), std::min(mNumOutputs, out.numChannels()));

    mNumTailFramesRemaining--;
    return (mNumTailFramesRemaining > 0) ? AudioEffectState::TailRemaining : AudioEffectState::TailComplete;
}

void ReverbEffect::apply_float4(const float* reverbTimes,
                                const float* in,
                                float* const* out,
                                int numOutputs)
{
    PROFILE_FUNCTION();

    float clampedReverbTimes[Bands::kNumBands];
    for (auto i = 0; i < Bands::kNumBands; ++i)
    {
        clampedReverbTimes[i] = std::max(0.1f, reverbTimes[i]);
    }

    for (auto i = 0; i < kNumDelays; ++i)
    {
        float absorptiveGains[Bands::kNumBands];
        calcAbsorptiveGains(clampedReverbTimes, mDelayValues[i] + mFrameSize, absorptiveGains);

        IIR iir[Bands::kNumBands];
        calcBandFilters(absorptiveGains, true, iir);

        for (auto j = 0; j < Bands::kNumBands; ++j)
        {
            mAbsorptive[i][j][mCurrent].setFilter(iir[j]);
        }
    }

    float toneCorrectionGains[Bands::kNumBands];
    calcToneCorrectionGains(clampedReverbTimes, toneCorrectionGains);

    IIR iir[Bands::kNumBands];
    calcBandFilters(toneCorrectionGains, false, iir);

    for (auto i = 0; i < mNumOutputs; ++i)
    {
        for (auto j = 0; j < Bands::kNumBands; ++j)
        {
            mToneCorrection[i][j][mCurrent].setFilter(iir[j]);
        }
    }

    for (auto i = 0; i < kNumDelays; ++i)
    {
        mDelayLines[i].get(mFrameSize, mXOld[i]);

        for (auto j = 0; j < Bands::kNumBands; ++j)
        {
            mAbsorptive[i][j][mCurrent].apply(mFrameSize, mXOld[i], mXOld[i]);
        }
    }

    float4_t xOld[kNumDelays];
    float4_t xNew[kNumDelays];
    for (auto i = 0; i < mFrameSize; i += 4)
    {
        for (auto j = 0; j < kNumDelays; ++j)
        {
            xOld[j] = float4::loadu(&mXOld[j][i]);
        }

        multiplyHadamardMatrix(xOld, xNew);

        for (auto j = 0; j < kNumDelays; ++j)
        {
            float4::storeu(&mXNew[j][i], xNew[j]);
        }
    }

    for (auto i = 0; i < kNumDelays; ++i)
    {
        ArrayMath::add(mFrameSize, mXNew[i], in, mXNew[i]);

        mDelayLines[i].put(mFrameSize, mXNew[i]);
    }

    finishOutputs_float4(out, numOutputs);
}

void ReverbEffect::tail_float4(float* const* out,
                                int numOutputs)
{
    for (auto i = 0; i < kNumDelays; ++i)
    {
        mDelayLines[i].get(mFrameSize, mXOld[i]);

        for (auto j = 0; j < Bands::kNumBands; ++j)
        {
            mAbsorptive[i][j][mCurrent].apply(mFrameSize, mXOld[i], mXOld[i]);
        }
    }

    float4_t xOld[kNumDelays];
    float4_t xNew[kNumDelays];
    for (auto i = 0; i < mFrameSize; i += 4)
    {
        for (auto j = 0; j < kNumDelays; ++j)
        {
            xOld[j] = float4::loadu(&mXOld[j][i]);
        }

        multiplyHadamardMatrix(xOld, xNew);

        for (auto j = 0; j < kNumDelays; ++j)
        {
            float4::storeu(&mXNew[j][i], xNew[j]);
        }
    }

    for (auto i = 0; i < kNumDelays; ++i)
    {
        mDelayLines[i].put(mFrameSize, mXNew[i]);
    }

    finishOutputs_float4(out, numOutputs);
}

// Output k mixes the delay lines with row k of the Hadamard matrix, with the sign of line i flipped where the bent
// function (i0 i1) xor (i2 i3) of its bits is 1. The rows stay orthogonal, so the outputs are mutually uncorrelated.
// The all-ones row and column of the feedback matrix correlate the delay lines slightly. The Walsh-Hadamard
// transform of a bent function has a flat magnitude (O. S. Rothaus, "On 'bent' functions", J. Combinatorial Theory A
// 20(3), 1976), so every signed row has the same sum and each output carries the same energy.
void ReverbEffect::mixOutput(int output,
                             float* out) const
{
    memcpy(out, mXOld[0], mFrameSize * sizeof(float));

    for (auto i = 1; i < kNumDelays; ++i)
    {
        auto bent = ((i & 1) & ((i >> 1) & 1)) ^ (((i >> 2) & 1) & ((i >> 3) & 1));
        auto sign = ((std::bitset<4>(output & i).count() + bent) % 2 == 0) ? 1.0f : -1.0f;
        ArrayMath::scaleAccumulate(mFrameSize, mXOld[i], sign, out);
    }

    ArrayMath::scale(mFrameSize, out, 1.0f / kNumDelays, out);
}

void ReverbEffect::finishOutputs_float4(float* const* out,
                                         int numOutputs)
{
    for (auto i = 0; i < numOutputs; ++i)
    {
        mixOutput(i, out[i]);

        for (auto j = 0; j < mFrameSize; j += 4)
        {
            auto x = float4::loadu(&out[i][j]);

            for (auto k = 0; k < kNumAllpasses; ++k)
            {
                x = mAllpass[i][k].apply(x);
            }

            float4::storeu(&out[i][j], x);
        }

        for (auto j = 0; j < Bands::kNumBands; ++j)
        {
            mToneCorrection[i][j][mCurrent].apply(mFrameSize, out[i], out[i]);
        }
    }
}

int ReverbEffect::loopDelaySum() const
{
    auto sum = 0;
    for (auto i = 0; i < kNumDelays; ++i)
    {
        sum += mDelayValues[i] + mFrameSize;
    }

    return sum;
}

void ReverbEffect::calcDelaysForReverbTime(float reverbTime)
{
    int const primes[kNumDelays] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53};

    auto delaySum = 0.15f * reverbTime * mSamplingRate;
    auto delayMin = static_cast<int>(delaySum / kNumDelays);

    // A fixed sequence, so that every reverb with the same settings has the same delays on every platform.
    std::minstd_rand randomGenerator;

    for (auto i = 0; i < kNumDelays; ++i)
    {
        auto randomOffset = static_cast<int>(randomGenerator() % 101);
        mDelayValues[i] = nextPowerOfPrime(delayMin + randomOffset, primes[i]);
    }
}

namespace {

// The band whose filter is a broadband gain, so that equal band gains give a flat response.
constexpr int kBroadbandBand = Bands::kNumBands / 2;

// Gain of the filters that measure the response of each filter in each band.
constexpr float kPrototypeGainDB = -6.0f;

float gainToDB(float gain)
{
    return 20.0f * log10f(gain);
}

float dBToGain(float gainDB)
{
    return powf(10.0f, gainDB / 20.0f);
}

// The range of human hearing.
constexpr float kMinAudibleFrequency = 20.0f;
constexpr float kMaxAudibleFrequency = 20000.0f;

}

// The centre of a band on a log-frequency scale, within the range of hearing and below the Nyquist frequency.
float ReverbEffect::bandCentre(int band) const
{
    auto lowFrequency = std::max(Bands::kLowCutoffFrequencies[band], kMinAudibleFrequency);
    auto highFrequency = std::min({Bands::kHighCutoffFrequencies[band], kMaxAudibleFrequency, 0.5f * mSamplingRate});
    return sqrtf(lowFrequency * highFrequency);
}

// Each band gain applies at the centre of its band. The filters of adjacent bands overlap, so a filter set to the gain
// of its band does not give that band its gain. The solver maps band gains to filter gains through the inverse of the
// response of every filter at the centre of every band (V. Valimaki and J. Liski, "Accurate Cascade Graphic
// Equalizer", IEEE Signal Processing Letters 24(2), 2017). Between centres, the transition of each filter makes the
// gain in dB change smoothly with log frequency.
void ReverbEffect::calcBandGainSolver()
{
    float response[Bands::kNumBands][Bands::kNumBands];
    for (auto j = 0; j < Bands::kNumBands; ++j)
    {
        auto filter = calcBandFilter(j, dBToGain(kPrototypeGainDB));
        for (auto i = 0; i < Bands::kNumBands; ++i)
        {
            if (j == kBroadbandBand)
                response[i][j] = 1.0f;
            else if (Bands::kLowCutoffFrequencies[i] >= 0.5f * mSamplingRate)
                response[i][j] = (i == j) ? 1.0f : 0.0f;
            else
                response[i][j] = gainToDB(filter.spectrum(2.0f * Math::kPi * bandCentre(i) / mSamplingRate)) / kPrototypeGainDB;
        }
    }

    for (auto i = 0; i < Bands::kNumBands; ++i)
    {
        for (auto j = 0; j < Bands::kNumBands; ++j)
        {
            mBandGainSolver[i][j] = (i == j) ? 1.0f : 0.0f;
        }
    }

    for (auto column = 0; column < Bands::kNumBands; ++column)
    {
        auto pivot = column;
        for (auto row = column + 1; row < Bands::kNumBands; ++row)
        {
            if (fabsf(response[row][column]) > fabsf(response[pivot][column]))
                pivot = row;
        }

        std::swap(response[column], response[pivot]);
        std::swap(mBandGainSolver[column], mBandGainSolver[pivot]);

        auto scale = 1.0f / response[column][column];
        for (auto k = 0; k < Bands::kNumBands; ++k)
        {
            response[column][k] *= scale;
            mBandGainSolver[column][k] *= scale;
        }

        for (auto row = 0; row < Bands::kNumBands; ++row)
        {
            if (row == column)
                continue;

            auto factor = response[row][column];
            for (auto k = 0; k < Bands::kNumBands; ++k)
            {
                response[row][k] -= factor * response[column][k];
                mBandGainSolver[row][k] -= factor * mBandGainSolver[column][k];
            }
        }
    }
}

IIR ReverbEffect::calcBandFilter(int band,
                                 float gain) const
{
    // Each filter changes its gain halfway, on a log-frequency scale, between the centres of adjacent bands.
    auto lowEdge = (band > 0) ? sqrtf(bandCentre(band - 1) * bandCentre(band)) : 0.0f;
    auto highEdge = (band < Bands::kNumBands - 1) ? sqrtf(bandCentre(band) * bandCentre(band + 1)) : 0.0f;

    if (band == 0)
        return IIR::lowShelf(highEdge, gain, mSamplingRate);
    else if (band == Bands::kNumBands - 1)
        return IIR::highShelf(lowEdge, gain, mSamplingRate);
    else
        return IIR::peaking(lowEdge, highEdge, gain, mSamplingRate);
}

// With limitToUnity, the response stays at or below 0 dB at every frequency, so that a loop through the filters
// cannot grow.
void ReverbEffect::calcBandFilters(const float* gains,
                                   bool limitToUnity,
                                   IIR* filters) const
{
    float filterGainsDB[Bands::kNumBands];
    for (auto j = 0; j < Bands::kNumBands; ++j)
    {
        filterGainsDB[j] = 0.0f;
        for (auto i = 0; i < Bands::kNumBands; ++i)
        {
            filterGainsDB[j] += mBandGainSolver[j][i] * gainToDB(gains[i]);
        }
    }

    if (limitToUnity)
    {
        // The response of each shelf and peaking filter lies between 0 dB and its gain.
        auto peakGainDB = filterGainsDB[kBroadbandBand];
        for (auto j = 0; j < Bands::kNumBands; ++j)
        {
            if (j != kBroadbandBand)
                peakGainDB += std::max(0.0f, filterGainsDB[j]);
        }

        filterGainsDB[kBroadbandBand] -= std::max(0.0f, peakGainDB);
    }

    for (auto j = 0; j < Bands::kNumBands; ++j)
    {
        if (j == kBroadbandBand)
        {
            auto gain = dBToGain(filterGainsDB[j]);
            filters[j] = calcBandFilter(j, 1.0f);
            filters[j].m_iir2.b0 *= gain;
            filters[j].m_iir2.b1 *= gain;
            filters[j].m_iir2.b2 *= gain;
            filters[j].m_iir8.m_iir[0].b0 *= gain;
            filters[j].m_iir8.m_iir[0].b1 *= gain;
            filters[j].m_iir8.m_iir[0].b2 *= gain;
        }
        else
        {
            filters[j] = calcBandFilter(j, dBToGain(filterGainsDB[j]));
        }
    }
}

float ReverbEffect::sMinAbsorptiveGain = 1e-3f;

void ReverbEffect::calcAbsorptiveGains(const float* reverbTimes,
                                       int delay,
                                       float* gains)
{
    for (auto i = 0; i < Bands::kNumBands; ++i)
    {
        // Note: Limit the gains to avoid instability in IIR filter.
        gains[i] = std::max(expf(-(6.91f * delay) / (reverbTimes[i] * mSamplingRate)), sMinAbsorptiveGain);
    }
}

void ReverbEffect::calcToneCorrectionGains(const float* reverbTimes,
                                           float* gains)
{
    if (!mCorrectsTone)
    {
        for (auto i = 0; i < Bands::kNumBands; ++i)
        {
            gains[i] = 1.0f;
        }

        return;
    }

    for (auto i = 0; i < Bands::kNumBands; ++i)
    {
        gains[i] = sqrtf(1.0f / reverbTimes[i]);
    }

    auto maxGain = 0.0f;
    for (auto i = 0; i < Bands::kNumBands; ++i)
    {
        maxGain = std::max(maxGain, gains[i]);
    }
    
    for (auto i = 0; i < Bands::kNumBands; ++i)
    {
        gains[i] /= maxGain;
    }
}

void ReverbEffect::multiplyHadamardMatrix(const float4_t* in,
                                          float4_t* out)
{
    out[0]  = in[0] + in[1] + in[2] + in[3] + in[4] + in[5] + in[6] + in[7] + in[8] + in[9] + in[10] + in[11] + in[12] + in[13] + in[14] + in[15];
    out[1]  = in[0] - in[1] + in[2] - in[3] + in[4] - in[5] + in[6] - in[7] + in[8] - in[9] + in[10] - in[11] + in[12] - in[13] + in[14] - in[15];
    out[2]  = in[0] + in[1] - in[2] - in[3] + in[4] + in[5] - in[6] - in[7] + in[8] + in[9] - in[10] - in[11] + in[12] + in[13] - in[14] - in[15];
    out[3]  = in[0] - in[1] - in[2] + in[3] + in[4] - in[5] - in[6] + in[7] + in[8] - in[9] - in[10] + in[11] + in[12] - in[13] - in[14] + in[15];
    out[4]  = in[0] + in[1] + in[2] + in[3] - in[4] - in[5] - in[6] - in[7] + in[8] + in[9] + in[10] + in[11] - in[12] - in[13] - in[14] - in[15];
    out[5]  = in[0] - in[1] + in[2] - in[3] - in[4] + in[5] - in[6] + in[7] + in[8] - in[9] + in[10] - in[11] - in[12] + in[13] - in[14] + in[15];
    out[6]  = in[0] + in[1] - in[2] - in[3] - in[4] - in[5] + in[6] + in[7] + in[8] + in[9] - in[10] - in[11] - in[12] - in[13] + in[14] + in[15];
    out[7]  = in[0] - in[1] - in[2] + in[3] - in[4] + in[5] + in[6] - in[7] + in[8] - in[9] - in[10] + in[11] - in[12] + in[13] + in[14] - in[15];
    out[8]  = in[0] + in[1] + in[2] + in[3] + in[4] + in[5] + in[6] + in[7] - in[8] - in[9] - in[10] - in[11] - in[12] - in[13] - in[14] - in[15];
    out[9]  = in[0] - in[1] + in[2] - in[3] + in[4] - in[5] + in[6] - in[7] - in[8] + in[9] - in[10] + in[11] - in[12] + in[13] - in[14] + in[15];
    out[10] = in[0] + in[1] - in[2] - in[3] + in[4] + in[5] - in[6] - in[7] - in[8] - in[9] + in[10] + in[11] - in[12] - in[13] + in[14] + in[15];
    out[11] = in[0] - in[1] - in[2] + in[3] + in[4] - in[5] - in[6] + in[7] - in[8] + in[9] + in[10] - in[11] - in[12] + in[13] + in[14] - in[15];
    out[12] = in[0] + in[1] + in[2] + in[3] - in[4] - in[5] - in[6] - in[7] - in[8] - in[9] - in[10] - in[11] + in[12] + in[13] + in[14] + in[15];
    out[13] = in[0] - in[1] + in[2] - in[3] - in[4] + in[5] - in[6] + in[7] - in[8] + in[9] - in[10] + in[11] + in[12] - in[13] + in[14] - in[15];
    out[14] = in[0] + in[1] - in[2] - in[3] - in[4] - in[5] + in[6] + in[7] - in[8] - in[9] + in[10] + in[11] + in[12] + in[13] - in[14] - in[15];
    out[15] = in[0] - in[1] - in[2] + in[3] - in[4] + in[5] + in[6] - in[7] - in[8] + in[9] + in[10] - in[11] + in[12] - in[13] - in[14] + in[15];

    for (auto i = 0; i < kNumDelays; ++i)
    {
        out[i] = float4::mul(out[i], float4::set1(0.25f));
    }
}

int ReverbEffect::nextPowerOfPrime(int x,
                                   int p)
{
    auto m = static_cast<int>(roundf(logf(static_cast<float>(x)) / logf(static_cast<float>(p))));
    return static_cast<int>(pow(p, m));
}

}
