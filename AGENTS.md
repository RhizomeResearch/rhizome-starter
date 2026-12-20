# Maintain the integration examples

Preserve the boundary from Xylax replay and device transform through the Meristax plan, Auxinax step and Lignax reload. Keep the fixtures offline, deterministic and small. Check successful updates independently of consumed batches. Test recovery using actual serialized artifacts.

When implementations or upstream designs change, run the affected example and `python ci/qualify.py local` with sibling checkouts. Update the [example table](README.md), corresponding journey in the docs repository and affected skill evidence together. The portal extracts functions from this checkout. Keep its references valid across moves. Follow each library's approval rules for `docs/designs/` and maintain affected `EGM.md` entries at the source.

Keep release lock updates separate from candidate qualification. Preserve explicit reinstalls in `ci/qualify.py local` because `uv sync` can reuse a previous candidate with the same version. For coordinated training API changes, [pin both GitLab revisions](README.md#release-checks) and check the resolved commits in `.wheels/qualification.json`.

On NixOS, run `devenv shell -- python ci/qualify.py local` for the JAX runtime libraries. Keep automatic sync off on shell entry to preserve candidate wheels and the optional `cuda` extra. Let JAX select the local backend. Keep `devenv test`, qualification and CI on CPU.

Review changed package versions, hashes and the full CPU run before adopting a scheduled lock. Never commit generated wheels, training outputs, private data or issue drafts.
