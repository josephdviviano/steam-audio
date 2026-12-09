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

#include "reverb_estimator.h"

#include <vector>


#include "array_math.h"
#include "propagation_medium.h"
#include "profiler.h"

namespace ipl {

// --------------------------------------------------------------------------------------------------------------------
// ReverbEstimator
// --------------------------------------------------------------------------------------------------------------------

const float ReverbEstimator::kEarlyReflectionsDuration = 0.08f;
const float ReverbEstimator::kMinEnergyForLineFit = -2.5f;
const float ReverbEstimator::kMaxEnergyForLineFit = -0.5f;
const float ReverbEstimator::kDiffusionEnergyThreshold = 1e-7f;

void ReverbEstimator::estimate(const EnergyField& energyField,
                               const AirAbsorptionModel& airAbsorption,
                               I3DL2Reverb& reverb)
{
    reverb.roomRolloff = 0.0f;
    reverb.lfReference = 250.0f;
    reverb.hfReference = 5000.0f;

    reverb.room = totalEnergyInHistogram(energyField[0][1], energyField.numBins());
    reverb.roomLow = totalEnergyInHistogram(energyField[0][0], energyField.numBins());
    reverb.roomHigh = totalEnergyInHistogram(energyField[0][2], energyField.numBins());

    reverb.reflectionsDelay = firstArrivalAfter(0.0f, energyField[0][1], energyField.numBins());
    reverb.reverbDelay = firstArrivalAfter(reverb.reflectionsDelay + kEarlyReflectionsDuration, energyField[0][1], energyField.numBins()) - reverb.reflectionsDelay;

    reverb.reflections = totalEnergyInHistogramRange(0.0f, reverb.reflectionsDelay + kEarlyReflectionsDuration, energyField[0][1]) / reverb.room;
    reverb.reverb = 1.0f - reverb.reflections;

    reverb.decayTime = reverbTime(energyField[0][1], energyField.numBins(), airAbsorption, 1);
    reverb.decayHighRatio = reverbTime(energyField[0][2], energyField.numBins(), airAbsorption, 2) / reverb.decayTime;

    reverb.diffusion = diffusion(energyField[0][1], energyField.numBins(), reverb.reflectionsDelay + reverb.reverbDelay);
    reverb.density = modalDensity(energyField[0], energyField.numBins());

    convertUnits(reverb);
    clampToValidRanges(reverb);
}

void ReverbEstimator::estimate(const EnergyField& energyField,
                               const AirAbsorptionModel& airAbsorption,
                               Reverb& reverb)
{
    for (int i = 0; i < Bands::kNumBands; ++i)
    {
        reverb.reverbTimes[i] = std::max(reverbTime(energyField[0][i], energyField.numBins(), airAbsorption, i), 0.1f);
    }
}

void ReverbEstimator::applyReverbScale(const float* reverbScale,
                                       EnergyField& energyField)
{
    PROFILE_FUNCTION();

    for (auto i = 0; i < Bands::kNumBands; ++i)
    {
        auto energy = energyField[0][i];
        auto reverbTimeRatio = reverbScale[i];

        auto peakBin = 0;
        auto peakEnergy = 0.0f;
        ArrayMath::maxIndex(energyField.numBins(), energy, peakEnergy, peakBin);

        auto oldTotalEnergy = 0.0f;
        for (auto j = 0; j < energyField.numBins(); ++j)
        {
            oldTotalEnergy += energyField[0][i][j];
        }

        for (auto j = peakBin; j < energyField.numBins(); ++j)
        {
            auto oldEnergy = energy[j];
            if (oldEnergy <= 0.0f)
                continue;

            auto newEnergy = peakEnergy * powf(oldEnergy / peakEnergy, 1.0f / reverbTimeRatio);
            auto scalar = newEnergy / oldEnergy;

            for (auto k = 0; k < energyField.numChannels(); ++k)
            {
                energyField[k][i][j] *= scalar;
            }
        }

        auto newTotalEnergy = 0.0f;
        for (auto j = 0; j < energyField.numBins(); ++j)
        {
            newTotalEnergy += energyField[0][i][j];
        }

        auto energyScalar = (newTotalEnergy > 0.0f) ? oldTotalEnergy / newTotalEnergy : 1.0f;
        for (auto j = 0; j < energyField.numBins(); ++j)
        {
            for (auto k = 0; k < energyField.numChannels(); ++k)
            {
                energyField[k][i][j] *= energyScalar;
            }
        }
    }
}

float ReverbEstimator::totalEnergyInHistogramRange(float startTime,
                                                   float endTime,
                                                   const float* histogram)
{
    auto startBin = static_cast<int>(floorf(startTime / EnergyField::kBinDuration));
    auto endBin = static_cast<int>(floorf(endTime / EnergyField::kBinDuration));

    auto totalEnergy = 0.0f;
    for (auto i = startBin; i <= endBin; ++i)
    {
        totalEnergy += histogram[i];
    }

    return totalEnergy;
}

float ReverbEstimator::totalEnergyInHistogram(const float* histogram,
                                              int numBins)
{
    return totalEnergyInHistogramRange(0.0f, numBins * EnergyField::kBinDuration, histogram);
}

float ReverbEstimator::firstArrivalAfter(float startTime,
                                         const float* histogram,
                                         int numBins)
{
    auto firstArrivalTime = startTime;
    auto firstArrivalBin = static_cast<int>(floorf(firstArrivalTime / EnergyField::kBinDuration));

    for (auto i = firstArrivalBin; i < numBins; ++i, firstArrivalTime += EnergyField::kBinDuration)
    {
        if (histogram[i] > 0.0f)
            break;
    }

    return firstArrivalTime;
}

// The decay curve (EDC) of a histogram that ends at D falls to zero at D, so a line fitted to its log is too steep when
// the reverb time is long against D. The fit uses the model EDC(t) = A (e^(-kt) - e^(-kD)) with A and k free (N. Xiang,
// "Evaluation of reverberation times using a nonlinear regression approach", J. Acoust. Soc. Am. 98(4), 1995).
ReverbEstimator::DecayFit ReverbEstimator::fitDecay(const float* histogram,
                                                    int numBins)
{
    constexpr double kMinReverbTime = 0.01;
    constexpr double kMaxReverbTime = 100.0;
    constexpr int kNumSearchSteps = 24;
    constexpr int kNumRefineSteps = 20;

    DecayFit fit{};

    std::vector<double> decayCurve(std::max(numBins, 0));
    auto totalEnergy = 0.0;
    for (auto i = numBins - 1; i >= 0; --i)
    {
        totalEnergy += histogram[i];
        decayCurve[i] = totalEnergy;
    }

    if (totalEnergy < 1e-4)
        return fit;

    std::vector<double> times;
    std::vector<double> levels;
    for (auto i = 0; i < numBins; ++i)
    {
        auto level = log10(decayCurve[i] / totalEnergy);
        if (kMinEnergyForLineFit <= level && level <= kMaxEnergyForLineFit)
        {
            if (times.empty())
                fit.firstBin = i;

            fit.endBin = i + 1;
            times.push_back(i * EnergyField::kBinDuration);
            levels.push_back(level);
        }
    }

    if (times.size() < 2)
        return fit;

    const auto end = numBins * static_cast<double>(EnergyField::kBinDuration);
    const auto numPoints = static_cast<double>(times.size());

    // The mean offset of the data from the model is log10(A); the residual is the spread around it.
    auto offsetAndResidual = [&](double logReverbTime, double& offset)
    {
        auto decayRate = 6.0 * log(10.0) / exp(logReverbTime);
        auto modelLevel = [&](double t) { return (-decayRate * t / log(10.0)) + log10(-expm1(-decayRate * (end - t))); };

        offset = 0.0;
        for (size_t i = 0; i < times.size(); ++i)
            offset += levels[i] - modelLevel(times[i]);
        offset /= numPoints;

        auto residual = 0.0;
        for (size_t i = 0; i < times.size(); ++i)
        {
            auto difference = levels[i] - modelLevel(times[i]) - offset;
            residual += difference * difference;
        }
        return residual;
    };

    const auto logMin = log(kMinReverbTime);
    const auto logStep = (log(kMaxReverbTime) - logMin) / kNumSearchSteps;
    auto offset = 0.0;
    auto bestStep = 0;
    auto bestResidual = std::numeric_limits<double>::infinity();
    for (auto i = 0; i <= kNumSearchSteps; ++i)
    {
        auto residual = offsetAndResidual(logMin + i * logStep, offset);
        if (residual < bestResidual)
        {
            bestResidual = residual;
            bestStep = i;
        }
    }

    // Golden-section search between the neighbours of the best step.
    const auto kGoldenRatio = (sqrt(5.0) - 1.0) / 2.0;
    auto low = logMin + std::max(bestStep - 1, 0) * logStep;
    auto high = logMin + std::min(bestStep + 1, kNumSearchSteps) * logStep;
    auto a = high - kGoldenRatio * (high - low);
    auto b = low + kGoldenRatio * (high - low);
    auto residualA = offsetAndResidual(a, offset);
    auto residualB = offsetAndResidual(b, offset);
    for (auto i = 0; i < kNumRefineSteps; ++i)
    {
        if (residualA < residualB)
        {
            high = b;
            b = a;
            residualB = residualA;
            a = high - kGoldenRatio * (high - low);
            residualA = offsetAndResidual(a, offset);
        }
        else
        {
            low = a;
            a = b;
            residualA = residualB;
            b = low + kGoldenRatio * (high - low);
            residualB = offsetAndResidual(b, offset);
        }
    }

    auto logReverbTime = 0.5 * (low + high);
    offsetAndResidual(logReverbTime, offset);
    fit.reverbTime = static_cast<float>(exp(logReverbTime));
    fit.amplitude = static_cast<float>(pow(10.0, offset));
    return fit;
}

float ReverbEstimator::reverbTime(const float* histogram,
                                  int numBins,
                                  const AirAbsorptionModel& airAbsorption,
                                  int band)
{
    // The air absorption model gives an amplitude gain over a distance.
    std::vector<float> energy(std::max(numBins, 0));
    for (auto i = 0; i < numBins; ++i)
    {
        auto distance = (i + 0.5f) * EnergyField::kBinDuration * PropagationMedium::kSpeedOfSound;
        auto airGain = airAbsorption.evaluate(distance, band);
        energy[i] = histogram[i] * airGain * airGain;
    }

    return fitDecay(energy.data(), numBins).reverbTime;
}

// A path that reaches the bounce limit stops adding energy, so the bins from numCompleteBins on hold too little. Each
// band continues there with the decay and level fitted to the bins before. Each channel keeps its ratio to channel 0
// over the fitted bins. A band with no decay to fit keeps its bins.
void ReverbEstimator::continueDecay(EnergyField& energyField,
                                    int numCompleteBins)
{
    numCompleteBins = std::max(numCompleteBins, 0);
    if (numCompleteBins >= energyField.numBins())
        return;

    for (auto band = 0; band < Bands::kNumBands; ++band)
    {
        auto fit = fitDecay(energyField[0][band], numCompleteBins);
        if (fit.reverbTime <= 0.0f)
            continue;

        auto totalEnergy = 0.0;
        for (auto i = 0; i < numCompleteBins; ++i)
            totalEnergy += energyField[0][band][i];

        std::vector<double> channelRatio(energyField.numChannels(), 0.0);
        auto fittedEnergy = 0.0;
        for (auto i = fit.firstBin; i < fit.endBin; ++i)
            fittedEnergy += energyField[0][band][i];

        for (auto channel = 0; channel < energyField.numChannels(); ++channel)
        {
            auto channelEnergy = 0.0;
            for (auto i = fit.firstBin; i < fit.endBin; ++i)
                channelEnergy += energyField[channel][band][i];

            channelRatio[channel] = (fittedEnergy > 0.0) ? channelEnergy / fittedEnergy : 0.0;
        }

        auto decayRate = 6.0 * log(10.0) / fit.reverbTime;
        auto binFraction = -expm1(-decayRate * EnergyField::kBinDuration);
        for (auto i = numCompleteBins; i < energyField.numBins(); ++i)
        {
            auto energy = fit.amplitude * totalEnergy * exp(-decayRate * i * EnergyField::kBinDuration) * binFraction;
            for (auto channel = 0; channel < energyField.numChannels(); ++channel)
            {
                energyField[channel][band][i] = static_cast<float>(channelRatio[channel] * energy);
            }
        }
    }
}

float ReverbEstimator::diffusion(const float* histogram,
                                 int numBins,
                                 float startTime)
{
    auto startBin = static_cast<int>(floorf(startTime / EnergyField::kBinDuration));
    auto endBin = numBins - 1;

    // Find the last non-zero bin in the histogram.
    for (auto i = numBins - 1; i >= startBin; --i)
    {
        if (histogram[i] > 0.0f)
        {
            endBin = i;
            break;
        }
    }

    // If not enough bins have non-zero values, just set the diffusion to 100%.
    if (startBin == endBin)
        return 100.0f;

    // Now define the diffusion as the percentage of bins between startBin and endBin
    // whose energy values are above a threshold.
    auto numBinsAboveThreshold = 0;
    for (auto i = startBin; i <= endBin; ++i)
    {
        if (histogram[i] >= kDiffusionEnergyThreshold)
        {
            numBinsAboveThreshold++;
        }
    }

    return 100.0f * (numBinsAboveThreshold / (endBin - startBin + 1.0f));
}

float ReverbEstimator::modalDensity(const float* const* echogram,
                                    int numBins)
{
    auto lowFreqEnergy = 0.0f;
    auto midFreqEnergy = 0.0f;
    auto highFreqEnergy = 0.0f;

    // Calculate the total energy in each band of the echogram.
    for (auto i = 0; i < numBins; ++i)
    {
        lowFreqEnergy += echogram[0][i];
        midFreqEnergy += echogram[1][i];
        highFreqEnergy += echogram[2][i];
    }

    // Find the difference in energy between the band with the most energy and the band with the least energy.
    auto minEnergy = std::min({ lowFreqEnergy, midFreqEnergy, highFreqEnergy });
    auto maxEnergy = std::max({ lowFreqEnergy, midFreqEnergy, highFreqEnergy });

    // If there's nearly zero energy in the echogram, use a modal density of 100%. Otherwise, define
    // the modal density as the ratio of the difference between the minimum and maximum energy to the maximum
    // energy (as a percentage).
    return (maxEnergy < std::numeric_limits<float>::min()) ? 100.0f : 100.0f * (1.0f - ((maxEnergy - minEnergy) / maxEnergy));
}

void ReverbEstimator::convertUnits(I3DL2Reverb& parameters)
{
    parameters.room = 1000.0f * log10f(parameters.room);
    parameters.roomLow = 1000.0f * log10f(parameters.roomLow);
    parameters.roomHigh = 1000.0f * log10f(parameters.roomHigh);
    parameters.reflections = 1000.0f * log10f(parameters.reflections);
    parameters.reverb = 1000.0f * log10f(parameters.reverb);
}

void ReverbEstimator::clampToValidRanges(I3DL2Reverb& parameters)
{
    parameters.room = std::min(std::max(-10000.0f, parameters.room), 0.0f);
    parameters.roomHigh = std::min(std::max(-10000.0f, parameters.roomHigh), 0.0f);
    parameters.roomLow = std::min(std::max(-10000.0f, parameters.roomLow), 0.0f);
    parameters.decayTime = std::min(std::max(0.1f, parameters.decayTime), 20.0f);
    parameters.decayHighRatio = std::min(std::max(0.1f, parameters.decayHighRatio), 2.0f);
    parameters.reflections = std::min(std::max(-10000.0f, parameters.reflections), 1000.0f);
    parameters.reflectionsDelay = std::min(std::max(0.0f, parameters.reflectionsDelay), 0.3f);
    parameters.reverb = std::min(std::max(-10000.0f, parameters.reverb), 2000.0f);
    parameters.reverbDelay = std::min(std::max(0.0f, parameters.reverbDelay), 0.1f);
    parameters.diffusion = std::min(std::max(0.0f, parameters.diffusion), 100.0f);
    parameters.density = std::min(std::max(0.0f, parameters.density), 100.0f);
}

}
