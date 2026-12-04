---
name: vector-releases
description: A vector or table released by one mechanism is charged by how far ONE individual moves the WHOLE vector in L1; each mechanism call is its own release.
---
1. List every vector or table one mechanism call releases: stacked group sums or counts, a histogram, a matrix, a
   coefficient vector (Dwork & Roth 2014, Definition 3.1).
2. Its L1 sensitivity is how far ONE individual moves the WHOLE vector: add up every entry one row feeds. A row
   that adds up to c to each of m entries moves the vector by m * c, not c (Dwork & Roth 2014, Definition 3.1).
3. Bound it: clip each row's contribution to a public L1 bound before summing (or cap the entries one individual
   touches at k), then calibrate to that bound (Dwork & Roth 2014, sec 3.3).
4. Under replace-one double it: one row's contribution leaves and another's arrives (Dwork & Roth 2014, sec 3.3,
   histogram queries).
5. In OpenDP give that L1 bound as the d_in of the vector measurement (l1_distance) and read its epsilon from
   map(d_in); in diffprivlib or NumPy use it as the sensitivity (OpenDP docs, measurements).
6. Each mechanism call is a release with its own charge. Several releases cannot share one charge: add the
   epsilons of every call (Dwork & Roth 2014, Theorem 3.16).
Check: call check_privacy (rule vector_per_entry).
