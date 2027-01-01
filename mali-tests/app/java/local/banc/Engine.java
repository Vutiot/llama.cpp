package local.banc;

/** One llama.cpp version, compiled in its own native library. */
public abstract class Engine {
    public interface Out { boolean onToken(byte[] piece); }

    public abstract long load(byte[] path, int ctx, int threads, boolean noCoopmat);
    public abstract void reset(long h);
    public abstract void free(long h);
    public abstract String device();
    public abstract double[] run(long h, byte[] text, int max, Out out);
}
