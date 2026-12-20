# Notice and attribution

This repository contains research material for the SHRINCS+ signature-size challenge. It is licensed under the Apache
License 2.0 (see [LICENSE](Faycal-APACHE-2.0.txt)).

## What it builds on

- **The challenge project**, [Layr-Labs/shrincs.golf](https://github.com/Layr-Labs/shrincs.golf), Apache License 2.0:
  the contract, the trusted Lean definitions, the RISC-V model and the verifier. That project in turn uses
  [VCVio](https://github.com/Verified-zkEVM/VCVio) and [riscv-zkvm](https://github.com/Verified-zkEVM/riscv-zkvm), and
  a SPHINCS proof first developed in [leanMultisig](https://github.com/leanEthereum/leanMultisig). None of those trees
  is copied here; the Lean files in this repository are overlays on them.
- **Entries by other participants of the challenge.** Every entry here that changes an accepted entry keeps that
  entry's files where it did not need to change them. Files derived from another participant's accepted entry say so
  in their header. The entries we built on, by the submission identifiers of the challenge:

  | Our folder | Built on (submission) |
  |---|---|
  | `challenge/p852` | `23aece34` |
  | `challenge/p851` | `5e052658`, and our `8e750bc8` |
  | `challenge/p848` | `ecf9306b`, and our `8e750bc8`, `c25fe452` |
  | `challenge/p844f` | `ecd2db1d`, and our `8e750bc8`, `c25fe452` |
  | `challenge/p831` | `62ad48fd`, `c28de1f5`, `6a59849e` |
  | `challenge/p824` | `c5cfe450` and the entries it names |

  Each entry's own `release/` folder holds the dependency declaration and the public note that was, or would have been,
  submitted with it. The authors of those entries are credited in the challenge's records under those identifiers; we
  thank them. If an attribution here is incomplete or wrong, please open an issue and it will be corrected.
- **The proposed specification**, [SHRINCS/shrincs-bip](https://github.com/SHRINCS/shrincs-bip), by its authors, licensed
  CC0-1.0 or MIT. The studies under `proposal/` measure changes against it at commit
  `f6ec72bce4835a4b881a759c464c34c1aeb6d7a8`. It is not copied here; `proposal/fetch_sources.py` fetches it. The
  implementation in `proposal/shared-certificate/stateless.py` was written from its text.
- **Material used by the migration studies** under `proposal/background/migration/`. Two public tables of
  [Written in Bitcoin](https://github.com/SpdVpr/written-in-bitcoin-data) for block 978,959, dated 2026-12-06,
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), are copied unchanged under
  `exposure-census/tables/public/` as the first check of our own count. Forum posts of
  [Delving Bitcoin](https://delvingbitcoin.org) are cited by link and quoted in short phrases; they belong to
  their authors and are not copied here (`forum-map/fetch_forum.py` rebuilds a local export for the link checks).
  Earlier counts by duncan0k and shridlock, and every mechanism in the map, are credited where they are used.
- **Published techniques.** Constant-sum Winternitz encoding and the other published ideas the designs use are cited in
  the documents where they are used.

## Models

Parts of this work were written with AI models (Claude by Anthropic; GPT by OpenAI) under human direction. Every Lean
proof stated as VERIFIED or CERTIFIED was checked by the Lean kernel in a clean build.
