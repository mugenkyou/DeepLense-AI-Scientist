# Protocol: does Integrated Gradients from a smooth twin find the substructure? (#865 Phase 2)

Frozen before any CNN attribution from a twin baseline was computed on benchmark images.
The scripts were run on development group 0 (namespace `[360, 1]`) only to check that they
work. `protocol.sha256` holds this file's hash. Later changes go in the report, not here.

## Known beforehand

- All Phase 1 results. In particular, adding substructure at fixed ring size moves
  `z_c - z_no_sub` by 0.188 for cdm (one of five seeds negative) and 0.866 for axion. So
  for cdm there is little effect to attribute.
- Phase 1, blank baseline, `radial_enrichment` at the 50% mask, nominal images: trained
  0.740 (cdm) and 0.630 (axion); randomised 1.092 and 1.168; template 2.954 and 1.840.
- A check without any CNN, on the 27 benchmark groups:
  - Only 27% (cdm) and 19% (axion) of `sum |x - twin|` is substructure. The rest is noise
    that differs between the two images.
  - Phase 1's `radial_enrichment` divides by counts. From a twin baseline a radial-only
    model then scores up to 2.97 and a constant gradient up to 2.80, instead of 1. The
    footprint is where `x - twin` is large, and IG multiplies by `x - twin`. A high score
    would be an artefact.
  - Dividing by `|x - twin|` instead, the radial model scores exactly 1 again and the
    template 2.61 (cdm) and 1.89 (axion).
- The twin matches the effective Einstein radius only. Total flux differs by up to 7%.

## Fixed choices

- **Groups, checkpoints, IG:** as Phase 1: 27 groups, five trained and five randomised
  CNNs, the repository's `integrated_gradients`, 256 steps, the same normalisation, noise
  draw 0. Target: `z_c - z_no_sub`.
- **Pairs:** nominal image against its smooth twin (primary); ring_matched image against
  no_sub (replication; no_sub is that image's exact smooth twin).
- **Baselines:** `twin`, the observed twin counts (primary); `held`, `x` minus the noiseless
  substructure counts, so both ends share one noise realisation (secondary; it can be
  negative in places, which is reported and not clipped); `noise`, twin draw 1 to twin
  draw 0, holding no substructure (descriptive).
- **Primary metric:** `radial_enrichment` with `delta = x - baseline` as input, 50% mask. For
  the blank baseline `delta` is the counts, which is Phase 1's metric unchanged.
- **Secondary:** 80% and top-5% masks; plain shares and enrichment; positive, negative and
  outside sums; `bright_enrichment` (compared within 3-pixel ring x brightness fifth); a
  control region matched on ring and brightness; the difference of two blank maps.
- **Linear controls:** ridge (radial only), template (angular only, the ceiling) and a unit
  gradient (geometry alone).
- **Patch test** (forward passes, 100 groups, 4 draws): copy only the footprint, only the
  control region, or everything else from the substructure image into the twin. Also add the
  noiseless substructure with and without its angular structure, keeping every ring total.
  A radial-only model cannot tell those two apart.
- **Statistics:** as Phase 1. Group bootstrap and Student-t over seeds, never merged, no
  p-values, per-seed values always given. "Established" means both 95% intervals exclude
  the null value.
- **Exclusions:** none planned (all 27 groups passed Phase 1's S/N rule). Failed or
  non-finite maps stop the run. Undefined ratios are counted.

## Decision rules

1. **Localisation.** Smooth-twin IG finds the substructure if the trained score is
   established above 1 **and** established above the randomised CNNs. Only the first:
   a location effect is not ruled out. Neither: null.
2. **Against the radial-only control.** The first half of rule 1, since the ridge is 1.
3. **Seeds.** Holds across seeds only if all five are above 1 and above the randomised mean.
4. **cdm and axion** are decided separately and also compared within groups.
5. **Prediction changes.** `sum(IG)` equals the prediction change by construction and is not
   evidence. The evidence is the patch test: footprint effect minus control effect
   established, and the angular effect (with minus without angular structure) established.
   Signed IG on the footprint is then compared with the footprint patch effect over groups.
6. **Was the blank baseline masking sensitivity?** Supported only if the trained score rises
   from blank to twin by more than the randomised score does (established), **and** rule 1
   holds. A rise in both is a property of the metric.
7. A result counts as robust only if `ring_matched` and `held` agree in direction.

The template's score bounds what is detectable. A trained score near 1 is a real null only
if the template is clearly above 1.
