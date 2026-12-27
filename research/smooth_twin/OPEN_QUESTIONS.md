# Open questions

1. For the maintainer: is the fitted control acceptable despite its uneven radial mass (0.05 to 1.99 times the host's, visible in the images), or is `real − smeared` with the length test enough?
2. For the maintainer: should the length test be primary? It needs no fitted control and is the simpler experiment.
3. Do the ResNet and C4 networks follow the same length curve? The images of the cross-architecture study hold all lengths; its scoring keeps L ≥ 0.5″, so it would need `--min-length 0`.
4. Is CDM treated the same way? Its subhaloes also change the radial profile, and no matched twin exists for it.
5. Can a control match the radial light with *even* mass, for example with a penalty on jumps between annuli? That would be a new design with its own criteria and lenses.
6. If the training classes had equal radial profiles, would networks learn the substructure instead? That needs new training.
