# Mathematical framework — working draft, phase 4

Scope: the single RX/RX/CNOT-ring block in Fig. 2 of Zhang et al., DOI 10.1140/epjqt/s40507-026-00467-1, and a reconstructed single-step cell with shared output transformation. No assertion about unpublished source code, multiple non-Clifford re-uploading layers, or speedup over real hardware.

## Proposition 1: exact moments and sampling

Let the product input state consist of RX(u_j)|0>, where u_j=x_j+theta_j. The independent input measurement bits B_j have probabilities sin^2(u_j/2). A sequence of CNOTs acts as a reversible binary linear map A over GF(2), so the output measurement distribution is exactly that of AB mod 2. For any binary mask s, E[(-1)^(s^T AB)] = product_{j:(A^T s)_j=1} cos(u_j). This follows by independence and the fact that CNOTs permute computational basis amplitudes. Sampling takes O(n+g) operations for g CNOT gates. A pairwise covariance is the parity moment for the XOR of the two row masks minus the product of their means. For finite shots, shared samples preserve output correlations; the exact expectation model does not itself reproduce sampling variance.

For the ordered ring 0->1, 1->2, ..., n-1->0, the output supports are {1,...,n-1} and {0,...,k}, k=1,...,n-1. Products can be obtained by cumulative multiplication in O(n) time and memory. Gradients can likewise be evaluated in O(n) for a scalar downstream loss using reverse-mode differentiation of the product chain, without dividing by cosines. This is a specialized result, not an original general Clifford simulation theorem. Related work: Jozsa and Van den Nest, arXiv:1305.6190; dequantization via tensor networks, DOI 10.1103/PhysRevResearch.6.023218.

## Proposition 2: Jacobian scaling

For independent uniform angles on [-pi,pi], a parity product of order m has mean squared output 2^-m and expected squared gradient norm m*2^-m, by E[cos^2]=E[sin^2]=1/2. A ring of n>=2 has row orders n-1,2,3,...,n. Thus its Jacobian J satisfies E||J||_F^2 = sum_{m=2}^n m 2^-m + (n-1)2^-(n-1) = 3/2 + (n-4)2^-n. The normalized squared Jacobian E||J||_F^2/n is asymptotically 3/(2n). This is not exponential decay of the entire block; individual high-order rows can decay exponentially. For disjoint rings of fixed size b dividing n, the normalized squared Jacobian is [3/2+(b-4)2^-b]/b, independent of n. At b=4 it equals 3/8. Neither claim constitutes a barren plateau theorem for the full training loss or for correlated learned angles.

## Experimental protocol

Groups are connected components of a graph with edges if cleaned molecules share the same Bemis-Murcko scaffold or their radius-6, 1024-bit Morgan fingerprint Tanimoto similarity is >=0.60. GroupKFold assigns groups to five folds, with rotating test and validation folds and three training folds. All thresholds, model choices and width 64 were chosen after earlier exploratory work; this is internal re-evaluation, not preregistered or external validation. Mean of fold-wise AUCs, macro over eligible tasks for SIDER. Different models share the same splits. Model architectures and training choices are in distance_benchmark.py. SVM and logistic regression choose C from {0.1,1,10} by validation; neural checkpoint selection every ten epochs up to 80. Conditional paired bootstrap resamples connected components within each held-out fold, keeping fitted models fixed, and averages within-fold differences. It does not capture retraining/model selection uncertainty or provide confirmatory hypothesis tests. Replicates missing a class for a rare task omit that task; this may alter the macro task set. Test folds are disjoint but training sets overlap.

Results and all held-out predictions are in this archive. No external dataset or author code was used.
