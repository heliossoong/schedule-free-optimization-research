# Milestone 05A — Final Test Ready, Not Consumed

## Completed preparation

- E1 selections and E2 material-effect conclusions are immutable.
- The final-test plan contains exactly 21 evaluations: 9 E1 selected checkpoints, 6 E2 direct checkpoints, and the same 6 E2 weights with locked BN-only recalibration.
- Every checkpoint path, SHA256, config digest, epoch, optimizer mode, expected parameter hash, and expected BN-buffer hash is recorded before test.
- Test normalization, loader order, batch size, sample aggregation, and mean/sample-SD reporting are fixed.
- Test results are explicitly forbidden from changing selection, BN handling, checkpoints, or plots used for selection.

## Access-order guarantee

The final runner must validate the authorization manifest, all implementation/artifact hashes, and the absence of a prior consumption record. It then prepares all 21 model states—including train-only BN recalibration—before constructing `FashionMNIST(train=False)`. A consumption record is created immediately before construction and prevents an ordinary second invocation.

## Verification

- 35/35 tests passed.
- Ready manifest and plan are read-only.
- Supplying `allow_test=True` with the ready manifest is rejected because its status is not `locked_for_test`.
- `results/preregistration/final_test.locked.json` does not exist.
- `results/final_test/consumption.json` does not exist.
- `test_set_accessed=false` remains true across every current manifest and analysis.

Ready-manifest internal SHA256: `ccc33eca8150ad99f265f774d856f2267a91f6dd93e205d76cbc3074203415d9`.

## User gate

The next irreversible step requires the exact authorization phrase: `锁定并一次性评估 test`. Until that instruction is received, do not run `scripts/lock_final_test.py` and do not invoke `scripts/run_final_test.py --allow-test`.
