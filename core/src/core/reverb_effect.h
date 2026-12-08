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

#pragma once

#include "audio_buffer.h"
#include "bands.h"
#include "delay.h"
#include "iir.h"
#include "matrix.h"
#include "reverb_estimator.h"

namespace ipl {

// --------------------------------------------------------------------------------------------------------------------
// ReverbEffect
// --------------------------------------------------------------------------------------------------------------------

struct ReverbEffectParams
{
    const Reverb* reverb = nullptr;
};

class ReverbEffect
{
public:
    static float sMinAbsorptiveGain;

    // The maximum number of outputs.
    static constexpr int kMaxOutputs = 16;

    // Each output carries the same reverb, uncorrelated with the other outputs.
    // With tone correction, each band of the output holds the same total energy for any reverb time. Without it,
    // each band of the output starts at the level of the input.
    ReverbEffect(const AudioSettings& audioSettings,
                 int numOutputs = 1,
                 bool toneCorrection = true);

    void reset();

    AudioEffectState apply(const ReverbEffectParams& params,
                           const AudioBuffer& in,
                           AudioBuffer& out);

    AudioEffectState tail(AudioBuffer& out);

    AudioEffectState tailApply(const AudioBuffer& in, AudioBuffer& out);

    int numTailSamplesRemaining() const { return mNumTailFramesRemaining * mFrameSize; }

    // The samples of all loops: each delay line plus the frame that it waits in.
    int loopDelaySum() const;

private:
    static constexpr int kNumDelays = kMaxOutputs;
    static constexpr int kNumAllpasses = 4;
    static constexpr float kToneCorrectionWeight = 0.5f;

    int mSamplingRate;
    int mFrameSize;
    int mNumOutputs;
    int mDelayValues[kNumDelays];
    Delay mDelayLines[kNumDelays];
    int mCurrent;
    bool mIsFirstFrame;
    bool mCorrectsTone;
    Allpass mAllpass[kMaxOutputs][kNumAllpasses];
    IIRFilterer mAbsorptive[kNumDelays][Bands::kNumBands][2];
    IIRFilterer mToneCorrection[kMaxOutputs][Bands::kNumBands][2];
    float mBandGainSolver[Bands::kNumBands][Bands::kNumBands];
    Array<float, 2> mXOld;
    Array<float, 2> mXNew;
    Reverb mPrevReverb;
    int mNumTailFramesRemaining;

    void (ReverbEffect::* mApplyDispatch)(const float* reverbTimes,
                                          const float* in,
                                          float* const* out,
                                          int numOutputs);

    void (ReverbEffect::* mTailDispatch)(float* const* out,
                                         int numOutputs);

    void calcDelaysForReverbTime(float reverbTime);

    float bandCentre(int band) const;

    void calcBandGainSolver();

    IIR calcBandFilter(int band,
                       float gain) const;

    void calcBandFilters(const float* gains,
                         bool limitToUnity,
                         IIR* filters) const;

    // The delay is the loop delay of a delay line: its length plus one frame.
    void calcAbsorptiveGains(const float* reverbTimes,
                             int delay,
                             float* gains);

    void calcToneCorrectionGains(const float* reverbTimes,
                                 float* gains);

    void apply_float4(const float* reverbTimes,
                      const float* in,
                      float* const* out,
                      int numOutputs);

    void apply_float8(const float* reverbTimes,
                      const float* in,
                      float* const* out,
                      int numOutputs);

    void tail_float4(float* const* out,
                     int numOutputs);
    void tail_float8(float* const* out,
                     int numOutputs);

    // Mixes the delay lines into one output, before its allpasses and tone correction.
    void mixOutput(int output,
                   float* out) const;

    void finishOutputs_float4(float* const* out,
                              int numOutputs);
    void finishOutputs_float8(float* const* out,
                              int numOutputs);

    static void multiplyHadamardMatrix(const float4_t* in,
                                       float4_t* out);

#if defined(IPL_ENABLE_FLOAT8)
    static void IPL_FLOAT8_ATTR multiplyHadamardMatrix(const float8_t* in,
                                       float8_t* out);
#endif

    static int nextPowerOfPrime(int x,
                                int p);
};

}
