package io.dboost;

/**
 * Minimal Java binding for the D-Boost C++17 native core (`_core.{dll,so,dylib}`).
 * Load the compiled shared library with `-Djava.library.path=...` and invoke via JNI/Panama.
 */
public final class DBoost {
    static {
        System.loadLibrary("_core");
    }

    private DBoost() {}

    /**
     * Native ensemble prediction entrypoint matching `_core.cpp` C ABI.
     */
    public static native void predictEnsembleCpp(
        float[] x,
        int nSamples,
        int nFeatures,
        int[] treeOffsets,
        int nTrees,
        int[] feature,
        float[] threshold,
        int[] left,
        int[] right,
        float[] value,
        byte[] defaultLeft,
        float learningRate,
        float[] outPreds
    );

    /**
     * Native ensemble training entrypoint matching `_core.cpp` C ABI.
     */
    public static native void fitEnsembleCpp(
        byte[] xQ,
        float[] y,
        float[] sampleWeight,
        int nSamples,
        int nFeatures,
        float[] binEdges,
        int nBins,
        int nEstimators,
        float lr,
        int maxDepth,
        float minChildWeight,
        float subsample,
        float colsampleBytree,
        float regLambda,
        float regAlpha,
        float gamma,
        int objType,
        float alpha,
        float logcoshGamma,
        int seed,
        float[] preds
    );
}
