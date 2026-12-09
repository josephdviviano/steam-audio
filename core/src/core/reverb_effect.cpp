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
    , mBandShelfDesigner(audioSettings.samplingRate)
{
#if defined(IPL_ENABLE_FLOAT8)
    mApplyDispatch = (gSIMDLevel() >= SIMDLevel::AVX) ? &ReverbEffect::apply_float8 : &ReverbEffect::apply_float4;
    mTailDispatch = (gSIMDLevel() >= SIMDLevel::AVX) ? &ReverbEffect::tail_float8 : &ReverbEffect::tail_float4;
#else
    mApplyDispatch = &ReverbEffect::apply_float4;
    mTailDispatch = &ReverbEffect::tail_float4;
#endif

    calcDelaysForReverbTime(10.0f);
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
        mAbsorptive[i].reset();
    }

    for (auto i = 0; i < mNumOutputs; ++i)
    {
        for (auto j = 0; j < kNumAllpasses; ++j)
        {
            mAllpass[i][j].reset();
        }

        mToneCorrection[i].reset();
    }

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

    setFilters(clampedReverbTimes);

    for (auto i = 0; i < kNumDelays; ++i)
    {
        mDelayLines[i].get(mFrameSize, mXOld[i]);
        mAbsorptive[i].apply(mFrameSize, mXOld[i], mXOld[i]);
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
        mAbsorptive[i].apply(mFrameSize, mXOld[i], mXOld[i]);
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

        if (mCorrectsTone)
        {
            mToneCorrection[i].apply(mFrameSize, out[i], out[i]);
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

void ReverbEffect::setFilters(const float* reverbTimes)
{
    for (auto i = 0; i < kNumDelays; ++i)
    {
        float absorptiveGains[Bands::kNumBands];
        calcAbsorptiveGains(reverbTimes, mDelayValues[i] + mFrameSize, absorptiveGains);
        mAbsorptive[i].set(mBandShelfDesigner.design(absorptiveGains, true));
    }

    if (!mCorrectsTone)
        return;

    float toneCorrectionGains[Bands::kNumBands];
    calcToneCorrectionGains(reverbTimes, toneCorrectionGains);
    auto toneCorrection = mBandShelfDesigner.design(toneCorrectionGains, false);
    for (auto i = 0; i < mNumOutputs; ++i)
    {
        mToneCorrection[i].set(toneCorrection);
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
