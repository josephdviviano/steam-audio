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

#include "array_math.h"
#include "hybrid_reverb_effect.h"
#include "reconstructor.h"
#include "sh.h"
#include "profiler.h"

namespace ipl {

// --------------------------------------------------------------------------------------------------------------------
// HybridReverbEffect
// --------------------------------------------------------------------------------------------------------------------

HybridReverbEffect::HybridReverbEffect(const AudioSettings& audioSettings,
                                       const HybridReverbEffectSettings& effectSettings)
    : mFrameSize(audioSettings.frameSize)
    , mConvolutionEffect(audioSettings, OverlapSaveConvolutionEffectSettings{effectSettings.numChannels, effectSettings.irSize})
    , mParametricEffect(audioSettings, effectSettings.numChannels, false)
    , mEQEffect(audioSettings)
    , mGainEffect(audioSettings)
    , mDelayEffect(audioSettings, DelayEffectSettings{2 * effectSettings.irSize})
    , mDelayTemp(1, audioSettings.frameSize)
    , mEQTemp(1, audioSettings.frameSize)
    , mGainTemp(1, audioSettings.frameSize)
    , mReverbTemp(std::min(effectSettings.numChannels, ReverbEffect::kMaxOutputs), audioSettings.frameSize)
{
    mTailGain = hybridTailGain(audioSettings.samplingRate, mParametricEffect.loopDelaySum());
    reset();
}

void HybridReverbEffect::reset()
{
    mConvolutionEffect.reset();
    mParametricEffect.reset();
    mEQEffect.reset();
    mGainEffect.reset();
    mDelayEffect.reset();

    mConvolutionEffectState = AudioEffectState::TailComplete;
    mParametricEffectState = AudioEffectState::TailComplete;
    mEQEffectState = AudioEffectState::TailComplete;
    mGainEffectState = AudioEffectState::TailComplete;
    mDelayEffectState = AudioEffectState::TailComplete;
}

AudioEffectState HybridReverbEffect::apply(const HybridReverbEffectDirectParams& params, const AudioBuffer& in, AudioBuffer& out)
{
    assert(in.numSamples() == out.numSamples());
    assert(in.numChannels() == 1);

    PROFILE_FUNCTION();

    if (params.fftIR)
    {
        OverlapSaveConvolutionEffectDirectParams overlapSaveParams{};
        overlapSaveParams.fftIR = params.fftIR;
        overlapSaveParams.fftIRUpdated = params.fftIRUpdated;
        overlapSaveParams.numChannels = params.numChannels;
        overlapSaveParams.numSamples = params.numSamples;

        mConvolutionEffectState = mConvolutionEffect.apply(overlapSaveParams, in, out);
    }
    else
    {
        out.makeSilent();
        mConvolutionEffectState = AudioEffectState::TailComplete;
    }

    float _eqCoeffs[Bands::kNumBands];
    for (auto i = 0; i < Bands::kNumBands; ++i)
    {
        _eqCoeffs[i] = params.eqCoeffs[i];
    }

    auto gain = mTailGain;
    EQEffect::normalizeGains(_eqCoeffs, gain);

    DelayEffectParams delayParams{};
    delayParams.delayInSamples = params.delay;

    mDelayEffectState = mDelayEffect.apply(delayParams, in, mDelayTemp);

    EQEffectParams eqParams{};
    eqParams.gains = _eqCoeffs;

    mEQEffectState = mEQEffect.apply(eqParams, mDelayTemp, mEQTemp);

    GainEffectParams gainParams{};
    gainParams.gain = gain;

    mGainEffectState = mGainEffect.apply(gainParams, mEQTemp, mGainTemp);

    ReverbEffectParams reverbParams{};
    reverbParams.reverb = params.reverb;

    mParametricEffectState = mParametricEffect.apply(reverbParams, mGainTemp, mReverbTemp);

    addReverb(out);

    if (mConvolutionEffectState == AudioEffectState::TailRemaining ||
        mParametricEffectState == AudioEffectState::TailRemaining ||
        mEQEffectState == AudioEffectState::TailRemaining ||
        mGainEffectState == AudioEffectState::TailRemaining ||
        mDelayEffectState == AudioEffectState::TailRemaining)
    {
        return AudioEffectState::TailRemaining;
    }
    else
    {
        return AudioEffectState::TailComplete;
    }
}

AudioEffectState HybridReverbEffect::apply(const HybridReverbEffectParams& params,
                                           const AudioBuffer& in,
                                           AudioBuffer& out)
{
    assert(in.numSamples() == out.numSamples());
    assert(in.numChannels() == 1);

    PROFILE_FUNCTION();

    if (params.fftIR)
    {
        OverlapSaveConvolutionEffectParams overlapSaveParams{};
        overlapSaveParams.fftIR = params.fftIR;
        overlapSaveParams.numChannels = params.numChannels;
        overlapSaveParams.numSamples = params.numSamples;

        mConvolutionEffectState = mConvolutionEffect.apply(overlapSaveParams, in, out);
    }
    else
    {
        out.makeSilent();
        mConvolutionEffectState = AudioEffectState::TailComplete;
    }

    float _eqCoeffs[Bands::kNumBands];
    for (auto i = 0; i < Bands::kNumBands; ++i)
    {
        _eqCoeffs[i] = params.eqCoeffs[i];
    }

    auto gain = mTailGain;
    EQEffect::normalizeGains(_eqCoeffs, gain);

    DelayEffectParams delayParams{};
    delayParams.delayInSamples = params.delay;

    mDelayEffectState = mDelayEffect.apply(delayParams, in, mDelayTemp);

    EQEffectParams eqParams{};
    eqParams.gains = _eqCoeffs;

    mEQEffectState = mEQEffect.apply(eqParams, mDelayTemp, mEQTemp);

    GainEffectParams gainParams{};
    gainParams.gain = gain;

    mGainEffectState = mGainEffect.apply(gainParams, mEQTemp, mGainTemp);

    ReverbEffectParams reverbParams{};
    reverbParams.reverb = params.reverb;

    mParametricEffectState = mParametricEffect.apply(reverbParams, mGainTemp, mReverbTemp);

    addReverb(out);

    if (mConvolutionEffectState == AudioEffectState::TailRemaining ||
        mParametricEffectState == AudioEffectState::TailRemaining ||
        mEQEffectState == AudioEffectState::TailRemaining ||
        mGainEffectState == AudioEffectState::TailRemaining ||
        mDelayEffectState == AudioEffectState::TailRemaining)
    {
        return AudioEffectState::TailRemaining;
    }
    else
    {
        return AudioEffectState::TailComplete;
    }
}

AudioEffectState HybridReverbEffect::tail(AudioBuffer& out)
{
    out.makeSilent();

    if (mConvolutionEffectState == AudioEffectState::TailRemaining)
    {
        mConvolutionEffectState = mConvolutionEffect.tail(out);
    }

    if (mParametricEffectState == AudioEffectState::TailRemaining ||
        mEQEffectState == AudioEffectState::TailRemaining ||
        mGainEffectState == AudioEffectState::TailRemaining ||
        mDelayEffectState == AudioEffectState::TailRemaining)
    {
        if (mDelayEffectState == AudioEffectState::TailRemaining)
        {
            mDelayEffectState = mDelayEffect.tail(mDelayTemp);
            mEQEffectState = mEQEffect.tailApply(mDelayTemp, mEQTemp);
            mGainEffectState = mGainEffect.tailApply(mEQTemp, mGainTemp);
            mParametricEffectState = mParametricEffect.tailApply(mGainTemp, mReverbTemp);
        }
        else if (mEQEffectState == AudioEffectState::TailRemaining)
        {
            mEQEffectState = mEQEffect.tail(mEQTemp);
            mGainEffectState = mGainEffect.tailApply(mEQTemp, mGainTemp);
            mParametricEffectState = mParametricEffect.tailApply(mGainTemp, mReverbTemp);
        }
        else if (mGainEffectState == AudioEffectState::TailRemaining)
        {
            mGainEffectState = mGainEffect.tail(mGainTemp);
            mParametricEffectState = mParametricEffect.tailApply(mGainTemp, mReverbTemp);
        }
        else if (mParametricEffectState == AudioEffectState::TailRemaining)
        {
            mParametricEffectState = mParametricEffect.tail(mReverbTemp);
        }

        addReverb(out);
    }

    if (mConvolutionEffectState == AudioEffectState::TailRemaining ||
        mParametricEffectState == AudioEffectState::TailRemaining ||
        mEQEffectState == AudioEffectState::TailRemaining ||
        mGainEffectState == AudioEffectState::TailRemaining ||
        mDelayEffectState == AudioEffectState::TailRemaining)
    {
        return AudioEffectState::TailRemaining;
    }
    else
    {
        return AudioEffectState::TailComplete;
    }
}

// A diffuse field has the same energy in each orthonormal spherical harmonic channel. Each channel takes its own
// uncorrelated output of the parametric reverb.
void HybridReverbEffect::addReverb(AudioBuffer& out)
{
    auto scalar = SphericalHarmonics::evaluate(0, 0, Vector3f{});
    auto numChannels = std::min(out.numChannels(), mReverbTemp.numChannels());

    for (auto i = 0; i < numChannels; ++i)
    {
        ArrayMath::scale(mFrameSize, mReverbTemp[i], scalar, mReverbTemp[i]);
        ArrayMath::add(mFrameSize, out[i], mReverbTemp[i], out[i]);
    }
}

int HybridReverbEffect::numTailSamplesRemaining() const
{
    return std::max({
        mConvolutionEffect.numTailSamplesRemaining(),
        mParametricEffect.numTailSamplesRemaining(),
        mDelayEffect.numTailSamplesRemaining(),
        mEQEffect.numTailSamplesRemaining(),
        mGainEffect.numTailSamplesRemaining()
    });
}

}
