#!/bin/bash
# Compatibility wrapper: default RDF run is OH.
exec "$(dirname "$0")/run_nep_gpumd_rdf_oh.sh" "$@"
