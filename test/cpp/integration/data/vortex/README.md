# Vortex integration fixtures

The ordinary integration tests use the checked-in synthetic files. To regenerate them,
use `generate_fixtures.sh` or `lookahead_chunks.sh` in this directory.
Set `SIRIUS_VORTEX_SOURCE_DIR` to the checkout used to build Sirius.

The batching tests also use two optional larger files. Generate them locally.

```sh
pixi run env SIRIUS_VORTEX_SOURCE_DIR=/path/to/vortex \
  bash test/cpp/integration/data/vortex/batch_transport.sh
```

`batch_policy.vortex` contains two 250,000-row chunks.
`batch_transport.vortex` contains a string segment larger than 64 MiB.

On the CPU, run `[vortex_batch_options]` for reader limits and transport and
`[vortex_batch_diagnostics]` for diagnostic reporting. On the GPU, run
`[vortex_batch_gpu]` to compare both fixtures against the CPU reader.
