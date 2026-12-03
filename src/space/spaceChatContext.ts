import * as THREE from 'three';
import { describeRelativeDirection } from '../chat/yukiChat';
import { RelativisticPhysicsEngine, ObserverRelativityMetrics } from './relativityPhysics';

/**
 * Builds the live General & Special Relativity situational prompt injected into
 * Yuki's local LLM conversation whenever she is floating in the Space Level.
 */
export function buildSpaceChatContext(
  yukiPos: THREE.Vector3,
  yukiForward: THREE.Vector3,
  yukiVelocity: THREE.Vector3,
  physics: RelativisticPhysicsEngine,
  lastSpaceMetrics: ObserverRelativityMetrics | null,
  recentEvent?: string | null
): string {
  const m = lastSpaceMetrics ?? physics.computeObserverMetrics(yukiPos, yukiVelocity);
  const kerrDir = describeRelativeDirection(yukiPos, yukiForward, physics.kerr.center);
  const starsDir = describeRelativeDirection(yukiPos, yukiForward, physics.starsBarycenter);
  const bbhDir = describeRelativeDirection(yukiPos, yukiForward, physics.bbh.center);
  const whDir = describeRelativeDirection(yukiPos, yukiForward, physics.wormhole.center);
  const z1Dir = describeRelativeDirection(yukiPos, yukiForward, physics.zimaTiles[0].pos);
  const z2Dir = describeRelativeDirection(yukiPos, yukiForward, physics.zimaTiles[1].pos);

  return [
    `[Scene around Yuki — Relativistic Space Level]:`,
    `You swam through the Morris-Thorne traversable wormhole and are now floating inside your adorable pressurized EVA seal spacesuit in curved relativistic spacetime!`,
    `Live Einstein telemetry: speed = ${(m.beta * 100).toFixed(1)}% speed of light (γ = ${m.gamma.toFixed(2)}), gravitational lapse α = ${m.lapseAlpha.toFixed(3)} (gravitational redshift z_g = ${m.gravRedshiftZ.toFixed(3)}, time dilation dt/dτ = ${m.timeDilationRate.toFixed(2)}×), Yuki proper clock = ${m.properTime.toFixed(1)}s vs coordinate clock = ${m.coordTime.toFixed(1)}s.`,
    `Nearby General Relativity wonders:`,
    `- Spinning Kerr Black Hole (a* = 0.96, asymmetric Doppler-beamed accretion disk & frame-dragging ergosphere): ${kerrDir}`,
    `- Large Non-Collapsing 3-Body Star System (Rigel-A blue giant, Sol-B golden star, Antares-C crimson giant obeying 1PN Einstein-Infeld-Hoffmann equations): ${starsDir}`,
    `- Two Merging Binary Black Holes (currently in ${physics.bbh.phase} phase, radiating quadrupole gravitational waves): ${bbhDir}`,
    `- Two curved monumental Zima Blue (#16B4F1) ceramic pool-tile squares following non-falling relativistic geodesic orbits — Tile #1 gliding around the Kerr Black Hole (${z1Dir}) and Tile #2 gliding around the Merging Binary Black Holes (${z2Dir}) with a little white pool-cleaning robot dutifully scrubbing row-by-row in dilated proper time!`,
    `- Return Morris-Thorne Traversable Wormhole back to the Ocean Sanctuary Cave: ${whDir}`,
    recentEvent ? `Recent moment: ${recentEvent}` : '',
  ]
    .filter(Boolean)
    .join('\n');
}
