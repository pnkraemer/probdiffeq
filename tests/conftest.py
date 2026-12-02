"""Test-suite configuration."""

import jax


def pytest_configure(config, min_compile_time_secs=0.1, max_size_bytes=2**30):
    """Cache compiled JAX programs across tests and test runs.

    Many tests compile the same XLA programs, so a persistent cache
    shortens even the first run. Clear it with 'pytest --cache-clear'.

    Setting a maximum size makes JAX lock the cache (via filelock),
    which parallel pytest-xdist workers need to read entries safely.
    """
    cache_dir = config.cache.mkdir("jax_compilation_cache")
    jax.config.update("jax_compilation_cache_dir", str(cache_dir))
    jax.config.update(
        "jax_persistent_cache_min_compile_time_secs", min_compile_time_secs
    )
    jax.config.update("jax_compilation_cache_max_size", max_size_bytes)
