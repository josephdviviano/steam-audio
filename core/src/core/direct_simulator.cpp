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

#include "direct_simulator.h"

#include <algorithm>
#include <atomic>
#include <cmath>

namespace ipl {

// --------------------------------------------------------------------------------------------------------------------
// DirectSimulator
// --------------------------------------------------------------------------------------------------------------------

DirectSimulator::DirectSimulator(int maxNumOcclusionSamples)
{
    if (maxNumOcclusionSamples > 1)
    {
        mSphereVolumeSamples.resize(maxNumOcclusionSamples);
        Sampling::generateSphereVolumeSamples(maxNumOcclusionSamples, mSphereVolumeSamples.data());
    }
}

void DirectSimulator::simulate(const IScene* scene,
                               DirectSimulationFlags flags,
                               const CoordinateSpace3f& source,
                               const CoordinateSpace3f& listener,
                               const DistanceAttenuationModel& distanceAttenuationModel,
                               const AirAbsorptionModel& airAbsorptionModel,
                               const Directivity& directivity,
                               OcclusionType occlusionType,
                               float occlusionRadius,
                               int numOcclusionSamples,
                               int numTransmissionRays,
                               DirectSoundPath& directSoundPath)
{
    auto distance = (source.origin - listener.origin).length();

    if (flags & CalcDistanceAttenuation)
    {
        directSoundPath.distanceAttenuation = distanceAttenuationModel.evaluate(distance);
    }
    else
    {
        directSoundPath.distanceAttenuation = 1.0f;
    }

    if (flags & CalcAirAbsorption)
    {
        for (auto i = 0; i < Bands::kNumBands; ++i)
        {
            directSoundPath.airAbsorption[i] = airAbsorptionModel.evaluate(distance, i);
        }
    }
    else
    {
        for (auto i = 0; i < Bands::kNumBands; ++i)
        {
            directSoundPath.airAbsorption[i] = 1.0f;
        }
    }

    if (flags & CalcDelay)
    {
        directSoundPath.delay = directPathDelay(listener.origin, source.origin);
    }
    else
    {
        directSoundPath.delay = 0.0f;
    }

    if (flags & CalcDirectivity)
    {
        directSoundPath.directivity = directivity.evaluateAt(listener.origin, source);
    }
    else
    {
        directSoundPath.directivity = 1.0f;
    }

    // Constructor for DirectSoundPath sets the default value correctly.
    if (scene && (flags & CalcOcclusion))
    {
        switch (occlusionType)
        {
        case OcclusionType::Raycast:
            directSoundPath.occlusion =
                raycastOcclusion(*scene, listener.origin, source.origin);
            break;

        case OcclusionType::Volumetric:
            directSoundPath.occlusion =
                volumetricOcclusion(*scene, listener.origin, source.origin, occlusionRadius, numOcclusionSamples);
            break;

        default:
            directSoundPath.occlusion = 0.0f;
            break;
        }
    }
    else
    {
        directSoundPath.occlusion = 1.0f;
    }

    if (scene && (flags & CalcTransmission))
    {
        transmission(*scene, listener.origin, source.origin, directSoundPath.transmission, numTransmissionRays);
    }
    else
    {
        for (auto i = 0; i < Bands::kNumBands; ++i)
        {
            directSoundPath.transmission[i] = 1.0f;
        }
    }
}

float DirectSimulator::directPathDelay(const Vector3f& listener,
                                       const Vector3f& source)
{
    return (source - listener).length() / PropagationMedium::kSpeedOfSound;
}

float DirectSimulator::raycastOcclusion(const IScene& scene,
                                        const Vector3f& listenerPosition,
                                        const Vector3f& sourcePosition)
{
    return scene.isOccluded(listenerPosition, sourcePosition) ? 0.0f : 1.0f;
}

// Each source has a radius, and several points are sampled within the volume
// of this sphere. To calculate a source's volumetric occlusion factor, we first
// count the number of samples that are visible to the source. (If the source is
// close to a wall or the floor, some samples may stick out through the surface,
// and these should not be counted when calculating occlusion in the next step.
// Essentially the source is shaped like a subset of the sphere's volume, where
// the subset is determined by the volumetric samples that do not cross surface
// boundaries.) For each sample that's visible to the source, we check whether
// it's also visible to the listener. The fraction of samples visible to the
// source that are also visible to the listener is then the occlusion factor.
float DirectSimulator::volumetricOcclusion(const IScene& scene,
                                           const Vector3f& listenerPosition,
                                           const Vector3f& sourcePosition,
                                           float sourceRadius,
                                           int numSamples)
{
    auto occlusion = 0.0f;
    auto numValidSamples = 0;

    numSamples = std::min(numSamples, static_cast<int>(mSphereVolumeSamples.size(0)));

    for (auto i = 0; i < numSamples; ++i)
    {
        Sphere sphere(sourcePosition, sourceRadius);
        auto sample = Sampling::transformSphereVolumeSample(mSphereVolumeSamples[i], sphere);

        if (scene.isOccluded(sourcePosition, sample))
            continue;

        ++numValidSamples;

        if (!scene.isOccluded(listenerPosition, sample))
        {
            occlusion += 1.0f;
        }
    }

    if (numValidSamples == 0)
        return .0f;

    return occlusion / numValidSamples;
}

namespace {
std::atomic<float> gTransmissionThicknessWeight{1.0f};
}

void setTransmissionThicknessWeight(float weight)
{
    gTransmissionThicknessWeight.store(std::min(std::max(weight, 0.0f), 1.0f));
}

float transmissionThicknessWeight()
{
    return gTransmissionThicknessWeight.load();
}

// Transmission from the listener to the source. Rays alternate from both ends and collect up to numTransmissionRays
// surfaces. A surface that faces the listener and the next surface, when that one faces the source, are the two faces
// of one wall. Each face of a wall of thickness t scales its material's transmission by
// min(1, referenceThickness / t) ^ weight. The result is the square root of the product over all surfaces, or the one
// material for a single surface.
void DirectSimulator::transmission(const IScene& scene,
                                   const Vector3f& listenerPosition,
                                   const Vector3f& sourcePosition,
                                   float* transmissionFactors,
                                   int numTransmissionRays)
{
    assert(numTransmissionRays > 0);

    constexpr auto kRayOffset = 1e-2f;

    Ray rays[] = {
        Ray{listenerPosition, Vector3f::unitVector(sourcePosition - listenerPosition)},
        Ray{sourcePosition, Vector3f::unitVector(listenerPosition - sourcePosition)},
    };

    struct Surface
    {
        float position; // Distance from the listener along the segment.
        bool facesListener;
        const Material* material;
        float referenceThickness;
        float scale;
    };

    vector<Surface> surfaces;
    surfaces.reserve(numTransmissionRays);

    auto currentRayIndex = 0;
    float minDistances[] = {0.0f, 0.0f};
    auto maxDistance = (sourcePosition - listenerPosition).length();

    for (auto i = 0; i < numTransmissionRays; ++i)
    {
        const auto& ray = rays[currentRayIndex];
        auto& minDistance = minDistances[currentRayIndex];

        auto hit = scene.closestHit(ray, minDistance, maxDistance);
        if (!hit.isValid())
            break;

        const auto facesRayOrigin = Vector3f::dot(hit.normal, ray.direction) < 0.0f;
        Surface surface;
        surface.position = (currentRayIndex == 0) ? hit.distance : maxDistance - hit.distance;
        surface.facesListener = (currentRayIndex == 0) ? facesRayOrigin : !facesRayOrigin;
        surface.material = hit.material;
        surface.referenceThickness = hit.referenceThickness;
        surface.scale = 1.0f;
        surfaces.push_back(surface);

        minDistance = hit.distance + kRayOffset;
        if (minDistance >= maxDistance)
            break;

        if ((minDistances[0] + minDistances[1]) >= maxDistance)
            break;

        currentRayIndex = 1 - currentRayIndex;
    }

    std::sort(surfaces.begin(), surfaces.end(),
              [](const Surface& a, const Surface& b) { return a.position < b.position; });

    const auto weight = transmissionThicknessWeight();
    if (weight > 0.0f)
    {
        for (size_t i = 0; i + 1 < surfaces.size(); ++i)
        {
            if (!surfaces[i].facesListener || surfaces[i + 1].facesListener)
                continue;

            const auto thickness = surfaces[i + 1].position - surfaces[i].position;
            for (auto* face : {&surfaces[i], &surfaces[i + 1]})
            {
                if (face->referenceThickness > 0.0f && thickness > face->referenceThickness)
                    face->scale = powf(face->referenceThickness / thickness, weight);
            }
            ++i;
        }
    }

    for (auto i = 0; i < Bands::kNumBands; ++i)
    {
        auto product = 1.0f;
        for (const auto& surface : surfaces)
            product *= surface.material->transmission[i] * surface.scale;

        transmissionFactors[i] = (surfaces.size() <= 1) ? product : sqrtf(product);
    }
}

}
