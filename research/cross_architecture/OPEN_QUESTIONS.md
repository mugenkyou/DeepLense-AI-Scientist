# Open questions

For the maintainer:

1. Is a limit of 15% of each network's own vortex response acceptable beside 0.1 logits?
2. The Holm family is now ResNet and C4 only, with the CNN as reference and the hybrid as exploratory. You had asked for a correction across the architectures. Is this split right?
3. May the study start before #494, #425 and #731 are finished? It needs no training and about 20 minutes of compute.

Scientific:

4. If an arm does show an effect, is it the line or the graininess? That needs Phase 4's `disp` arm, on new lenses.
5. Does C4 invariance change the direction pattern of Phase 4? The networks are invariant to turning the *whole image*, not the vortex alone.
