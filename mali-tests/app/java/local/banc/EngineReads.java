package local.banc;

public final class EngineReads extends Engine {
    static { System.loadLibrary("llama_reads"); }
    public native long load(byte[] path, int ctx, int threads, boolean noCoopmat);
    public native void reset(long h);
    public native void free(long h);
    public native String device();
    public native double[] run(long h, byte[] text, int max, Out out);
}
