# Changelog

## [0.1.8](https://github.com/acidtib/bucle/compare/v0.1.7...v0.1.8) (2026-12-05)


### Features

* accept images over the OpenAI and Anthropic APIs ([#281](https://github.com/acidtib/bucle/issues/281)) ([2af294d](https://github.com/acidtib/bucle/commit/2af294da94a05a3fa8238a29deaa9080dd844c40))
* feed image embeddings into the prompt and key cached image spans ([#280](https://github.com/acidtib/bucle/issues/280)) ([4791334](https://github.com/acidtib/bucle/commit/4791334cacde049ca751912ff562cd88d3ad4a06))
* load and run the Inkling 2 Mini vision encoder ([#279](https://github.com/acidtib/bucle/issues/279)) ([b55a9ee](https://github.com/acidtib/bucle/commit/b55a9eed50ab7f90ff9e8241af9f7b43554edf3d))
* replace image parts with a text note instead of failing requests ([#275](https://github.com/acidtib/bucle/issues/275)) ([cd5e522](https://github.com/acidtib/bucle/commit/cd5e522431d1f8d9d464062b821a4ba97748dd04))
* scale bucle plan decode estimates by GPU memory bandwidth ([#276](https://github.com/acidtib/bucle/issues/276)) ([bf1dcc5](https://github.com/acidtib/bucle/commit/bf1dcc55b0ad6a10514f3c51662951be682afdca))


### Bug Fixes

* account for serialized framing in prefix cache budget ([#268](https://github.com/acidtib/bucle/issues/268)) ([ba239b0](https://github.com/acidtib/bucle/commit/ba239b047c034e4a37ab41f4197d587823577e4a))
* bound pool link confirm and probe streams with timeouts ([#271](https://github.com/acidtib/bucle/issues/271)) ([c6bbbfa](https://github.com/acidtib/bucle/commit/c6bbbfad55441bf9d47274e90064271f8d222714))
* exclude shmem from reclaimable cgroup v2 file cache ([#272](https://github.com/acidtib/bucle/issues/272)) ([8a60f8a](https://github.com/acidtib/bucle/commit/8a60f8a72815b2a2860c370c325722b78cae7390))
* handle nvidia-smi driver query failures in installer ([#265](https://github.com/acidtib/bucle/issues/265)) ([d2f5b33](https://github.com/acidtib/bucle/commit/d2f5b3372939218f2a70e6a8f0ed9fc702e52778))
* **hub:** keep finished parallel chunks on unexpected range responses ([#269](https://github.com/acidtib/bucle/issues/269)) ([3e0f9bc](https://github.com/acidtib/bucle/commit/3e0f9bc323a8f5d0405d5e2c9ec21db4ad7adbe9))
* randomize omitted HTTP sampling seeds ([#267](https://github.com/acidtib/bucle/issues/267)) ([a03fd98](https://github.com/acidtib/bucle/commit/a03fd986b2d24c8cd1be67aa113766d999113a68))
* rank route scores in IEEE total order so NaN picks stay valid ([#278](https://github.com/acidtib/bucle/issues/278)) ([259fc99](https://github.com/acidtib/bucle/commit/259fc997054051f56fdb242963342ae780daad5c))
* reject 0 GPUs in bucle plan, size VRAM per file, key bucle-plan by hardware ([#270](https://github.com/acidtib/bucle/issues/270)) ([f2931a6](https://github.com/acidtib/bucle/commit/f2931a6e0ee6b8ba14df57cbe559e1330ff8ff02))
* reject unroutable pool owner addresses and bind IPv6 owners ([#274](https://github.com/acidtib/bucle/issues/274)) ([536ec95](https://github.com/acidtib/bucle/commit/536ec95a4d91f232d0f6ae8665d601a745b43ed1))
* return Anthropic reasoning as thinking blocks and honor thinking ([#277](https://github.com/acidtib/bucle/issues/277)) ([a42dd9e](https://github.com/acidtib/bucle/commit/a42dd9e8f5d48f01305fda5537437ebbf84b0bbd))
* split pre-tokenizer input without regex backtracking ([#273](https://github.com/acidtib/bucle/issues/273)) ([20b26bb](https://github.com/acidtib/bucle/commit/20b26bbd2ec5c02b73006d7150002adc6f634b04))

## [0.1.7](https://github.com/acidtib/bucle/compare/v0.1.6...v0.1.7) (2026-12-04)


### Performance

* download GGUFs over several connections at once ([#237](https://github.com/acidtib/bucle/issues/237)) ([b323494](https://github.com/acidtib/bucle/commit/b323494c2108819ee4feb629e1f3b72404640740))


### Bug Fixes

* bucle plan shows progress and prints a terminal table ([#238](https://github.com/acidtib/bucle/issues/238)) ([1347e2f](https://github.com/acidtib/bucle/commit/1347e2feb3e8531e2fdcc05c6c253c32b91b96b1))
* bucle serve holds up against slow and malformed requests ([#239](https://github.com/acidtib/bucle/issues/239)) ([c1c067e](https://github.com/acidtib/bucle/commit/c1c067e7a2ca8d13068636269fb0b4ce447893f2))
* first run on cards newer than Pascal and without NVIDIA ([#247](https://github.com/acidtib/bucle/issues/247)) ([8bbf68a](https://github.com/acidtib/bucle/commit/8bbf68a2806bfdaefd5891a1e547477c4f48c2b7))
* malformed GGUF headers fail with an error, never a panic ([#240](https://github.com/acidtib/bucle/issues/240)) ([1ac50f4](https://github.com/acidtib/bucle/commit/1ac50f4f51434ff7dbabebddfecfc97e3650b2bc))

## [0.1.6](https://github.com/acidtib/bucle/compare/v0.1.5...v0.1.6) (2026-12-04)


### Bug Fixes

* hide developer commands from bucle --help ([#228](https://github.com/acidtib/bucle/issues/228)) ([5945544](https://github.com/acidtib/bucle/commit/59455443957d531c45871c8e521decb5e99b81e5))
* plan the Inkling 2 Mini repositories when bucle plan gets no source ([#225](https://github.com/acidtib/bucle/issues/225)) ([d3dc164](https://github.com/acidtib/bucle/commit/d3dc164b4dce7184a17c812182c766cbc79da6d2))

## [0.1.5](https://github.com/acidtib/bucle/compare/v0.1.4...v0.1.5) (2026-12-04)


### Features

* install script and a Quick start that uses it ([#219](https://github.com/acidtib/bucle/issues/219)) ([661a8d8](https://github.com/acidtib/bucle/commit/661a8d8f4a9e653bb774d00e96d6b5c21c8f7afe))


### Bug Fixes

* accept every safe GGUF file name in model references ([#192](https://github.com/acidtib/bucle/issues/192)) ([cbab76a](https://github.com/acidtib/bucle/commit/cbab76aac4d43b9c49865ace834926adcf6f74f4))
* align the NVFP4 factor plane to 4 bytes ([#205](https://github.com/acidtib/bucle/issues/205)) ([fae0bd0](https://github.com/acidtib/bucle/commit/fae0bd06940493ec68bf6236d1b849aa2c637096))
* apply one primary-GPU VRAM rule in plan and serve ([#210](https://github.com/acidtib/bucle/issues/210)) ([54c062b](https://github.com/acidtib/bucle/commit/54c062b6f0c2084d033bd652c3a4c8e65c4446c6))
* bound prefix cache reads by the bytes remaining ([#193](https://github.com/acidtib/bucle/issues/193)) ([730c343](https://github.com/acidtib/bucle/commit/730c343f7a0d4f9056c308c64cad814a2fbde6f1))
* cap --speculate below the verify limit ([#195](https://github.com/acidtib/bucle/issues/195)) ([1a84077](https://github.com/acidtib/bucle/commit/1a840770ae2da973d79d35aea5713655cb3a4c15))
* count prefill and preload uploads as ready on the first decode token ([#214](https://github.com/acidtib/bucle/issues/214)) ([de8df2e](https://github.com/acidtib/bucle/commit/de8df2e49f88e4ad652a2dd8d1616e2e628fe103))
* find the cgroup v1 memory limit inside a cgroup namespace ([#207](https://github.com/acidtib/bucle/issues/207)) ([72d6b96](https://github.com/acidtib/bucle/commit/72d6b96680da2d5450b65eeeae3b2626d39d8f3b))
* harden pool hints, directory modes, DNS timeouts and refusal text ([#204](https://github.com/acidtib/bucle/issues/204)) ([0fbaafe](https://github.com/acidtib/bucle/commit/0fbaafe7d2af5a634b8ee83b36109609fd805a44))
* include the applied device costs in the prefix cache identity ([#212](https://github.com/acidtib/bucle/issues/212)) ([729a415](https://github.com/acidtib/bucle/commit/729a41518537eac0b92438569cbceaaa073721e1))
* keep every expert resident and use trimmed budget in the balanced split ([#167](https://github.com/acidtib/bucle/issues/167)) ([ea39c48](https://github.com/acidtib/bucle/commit/ea39c48a1c15e1259649392f1498ed4eecab4734))
* keep pool join and link services up under idle connections ([#196](https://github.com/acidtib/bucle/issues/196)) ([bdf6357](https://github.com/acidtib/bucle/commit/bdf63575119486667270a859706cec9b5dc75261))
* let the Windows check reuse the oracle copied from Linux ([#213](https://github.com/acidtib/bucle/issues/213)) ([c344e0f](https://github.com/acidtib/bucle/commit/c344e0fb29a69e8d9aa433f990567033156c3cf8))
* make the compare_cuda gate checks able to fail and keep the old oracle ([#211](https://github.com/acidtib/bucle/issues/211)) ([d5dc1d6](https://github.com/acidtib/bucle/commit/d5dc1d64ec176d1a5de426d0bb4be3f892839913))
* make the prefix cache and serve/bench checks fail on mismatch ([#197](https://github.com/acidtib/bucle/issues/197)) ([0d383c3](https://github.com/acidtib/bucle/commit/0d383c363590de7d8d1a5cdebc939dd84594c482))
* poison the sequence when a prefill chunk fails part way ([#217](https://github.com/acidtib/bucle/issues/217)) ([d2c5711](https://github.com/acidtib/bucle/commit/d2c571119fa9a1535ec562f9e6d4f8f07d2a1129))
* re-plan the balanced expert split from measured device costs ([#200](https://github.com/acidtib/bucle/issues/200)) ([4fb37ad](https://github.com/acidtib/bucle/commit/4fb37ad53bd4b990c1f97eba1d67273049489b2b))
* recompute expert cache spare when the K/V loan returns ([#216](https://github.com/acidtib/bucle/issues/216)) ([d7e4927](https://github.com/acidtib/bucle/commit/d7e4927f30f4939bd80a4155014a601afd603ce2))
* refuse oversized or invalid requests without draining their bodies ([#215](https://github.com/acidtib/bucle/issues/215)) ([1752b7c](https://github.com/acidtib/bucle/commit/1752b7c097139c63a6607be9899c5560a3627258))
* report cached tokens only when the prefix was loaded ([#194](https://github.com/acidtib/bucle/issues/194)) ([da23f9d](https://github.com/acidtib/bucle/commit/da23f9dde761333916a290ea42c03a3ac4a08d36))
* size planned expert slots as repacked and reject invalid Q8 K/V widths ([#209](https://github.com/acidtib/bucle/issues/209)) ([861c601](https://github.com/acidtib/bucle/commit/861c6017b1b7fdf0c0e080b478bc435467445890))
* small bugs in run_tasks, route_table, bench.sh and watch-worker ([#198](https://github.com/acidtib/bucle/issues/198)) ([0785e01](https://github.com/acidtib/bucle/commit/0785e0177db32e54cd87b7f482b1cba94f7d3781))
* stop the decode miss thread when a visit launch fails ([#220](https://github.com/acidtib/bucle/issues/220)) ([fd98bfc](https://github.com/acidtib/bucle/commit/fd98bfcb07979dc688ed95a22ef8bc4326e64e60))
* validate draft anchors, keep the trace tap and drafter rewind consistent ([#206](https://github.com/acidtib/bucle/issues/206)) ([4b095bd](https://github.com/acidtib/bucle/commit/4b095bd29dabfb88cafffbfb769d30161386cfed))
* validate DSpark head counts and saved prefix context at load ([#208](https://github.com/acidtib/bucle/issues/208)) ([4ab8aab](https://github.com/acidtib/bucle/commit/4ab8aab671945046ae51a444a33d4cc20b14dfd3))


### Reverts

* restore the AGENTS.md merge rule ([#203](https://github.com/acidtib/bucle/issues/203)) ([4839dd3](https://github.com/acidtib/bucle/commit/4839dd332d2518beddf611fef2301549ee1b8fac))
