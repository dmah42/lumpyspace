import jax

# Full float32 matrix multiplies. On recent NVIDIA GPUs XLA otherwise runs
# float32 matmuls in TF32, whose 10-bit mantissa (~1e-3 relative precision)
# is coarser than the tolerances of the ray tracer and the CMB constraints.
# Everything imports src, so training, the tests and the benchmark all run
# the same arithmetic.
jax.config.update("jax_default_matmul_precision", "highest")
