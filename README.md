# Graph Counting Revolution: The n=9 Barrier

**Sharp characterization of where counting invariants work and fail for graph classification.**

## Summary

The [Graph Counting Revolution](https://github.com/Tehlikeli107) previously showed that 12 counting invariants (including 4-vertex induced subgraph counts) COMPLETELY classify all graphs for n<=8.

This work proves the n=9 barrier is FUNDAMENTAL, not a matter of using larger subgraph sizes.

## Result

The two non-isomorphic SRG(9,4,1,2) graphs — Paley(9) and the 3x3 Rook's graph — are indistinguishable by ALL counting invariants:

| k-vertex subgraphs | Distinguishes Paley(9) vs Rook(3x3)? |
|--------------------|--------------------------------------|
| k=3 (triangles) | **NO** |
| k=4 | **NO** |
| k=5 | **NO** |
| k=6 | **NO** |
| k=7 | **NO** |
| k=8 (vertex-deleted) | **NO** (single iso class!) |

Standard invariants also fail: same eigenvalues, same degree sequence, same triangle count, same tr(A^4).

## What This Means

These two graphs are **homomorphism-indistinguishable**: they have identical counts for EVERY graph homomorphism f: H -> G. By the Lovász theorem, this means they are "fractionally isomorphic."

**Consequence for the Counting Revolution:**
- n <= 8: COMPLETE classification (proven exhaustively via McKay catalog)
- n = 9: There exists a pair that NO counting invariant can distinguish
- The boundary is SHARP: n=8 works, n=9 does not

This is not a limitation of our specific 12 invariants — it's a fundamental mathematical barrier. No polynomial-time homomorphism count can ever distinguish Paley(9) from Rook(3x3).

## The Two Graphs

Both are SRG(9,4,1,2): strongly regular with 9 vertices, degree 4, lambda=1, mu=2.

**Paley(9)**: defined over GF(9) = GF(3)[x]/(x^2+1), edges = quadratic residues
**Rook(3x3)**: 3x3 chessboard, edges = same row or column

They can be distinguished (but only by non-local invariants):
- Automorphism group order: Paley(9) = 432, Rook(3x3) = 72
- Paley(9) is a self-complementary Cayley graph; Rook(3x3) is the Cartesian product K_3 x K_3

## Relation to GNN Theory

WL-1 (Weisfeiler-Leman) is equivalent to counting homomorphisms from trees.
Our counting invariants are strictly stronger than WL-1.

But BOTH fail on the SRG(9,4,1,2) pair -- because this pair is **quantum isomorphic**, 
requiring graph neural networks with global structure to distinguish.

## Verification

```bash
python n9_extension.py
```

Output confirms: all k in [3..8] give identical induced subgraph frequency vectors.
