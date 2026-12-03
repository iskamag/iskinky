#!/usr/bin/env python3
"""The GATE payload is keyed on `kind`: a mismatched record must not encode.

Before this contract, `QualiaFile.to_bytes()` emitted a payload under whatever `kind` the
caller chose and `from_bytes()` read a different one, so the codec could produce a
cartridge that the engine rejects or, worse, mis-parses (a THINK gate silently losing a
probe vector).
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.mi import qualia_io as Q  # noqa: E402

PROBE64 = Q.ProbeParams((0.5,) * 64, 0.1, 4.0)
PROBE_E = Q.ProbeParams((0.01,) * Q.QUALIA_E, 0.2, 2.0)
ROUTE = Q.RouteSoftParams(((87, 0.5, 8.0),))
NONE = Q.NoParams()


def _gate(kind: Q.GateKind, params) -> Q.Gate:
    return Q.Gate(kind, Q.GateCombine.AND, 33, 0, params)


class GateParamsContractTest(unittest.TestCase):
    def test_valid_pairings_round_trip(self):
        gates = [_gate(Q.GateKind.THINK, NONE),
                 _gate(Q.GateKind.MIX_WEIGHT, NONE),
                 _gate(Q.GateKind.ROUTE_SOFT, ROUTE),
                 _gate(Q.GateKind.CTRL_PROBE, PROBE64),
                 _gate(Q.GateKind.RES_PROBE, PROBE_E)]
        q = Q.QualiaFile(gates=gates)
        q.validate(strict=True)
        raw = q.to_bytes()
        self.assertEqual(Q.QualiaFile.from_bytes(raw, validate=True).to_bytes(), raw)

    def test_payload_kind_mismatch_is_rejected_before_encoding(self):
        bad = [
            (Q.GateKind.THINK, PROBE_E),        # no payload in the format -> silent loss
            (Q.GateKind.THINK, ROUTE),
            (Q.GateKind.MIX_WEIGHT, PROBE_E),
            (Q.GateKind.ROUTE_SOFT, NONE),
            (Q.GateKind.ROUTE_SOFT, PROBE_E),
            (Q.GateKind.CTRL_PROBE, ROUTE),
            (Q.GateKind.CTRL_PROBE, NONE),
            (Q.GateKind.RES_PROBE, PROBE64),    # wrong width
            (Q.GateKind.RES_PROBE, NONE),
        ]
        for kind, params in bad:
            with self.subTest(kind=kind.name, params=type(params).__name__):
                q = Q.QualiaFile(gates=[_gate(kind, params)])
                with self.assertRaises(Q.QualiaError):
                    q.validate()
                with self.assertRaises(Q.QualiaError):
                    q.to_bytes()
                with self.assertRaises(Q.QualiaError):
                    q.save("/dev/null")

    def test_route_soft_expert_bounds_still_checked(self):
        q = Q.QualiaFile(gates=[_gate(Q.GateKind.ROUTE_SOFT,
                                     Q.RouteSoftParams(((128, 0.0, 1.0),)))])
        with self.assertRaises(Q.QualiaError):
            q.validate()

    def test_gate_params_error_is_none_for_valid_records(self):
        self.assertIsNone(Q.gate_params_error(_gate(Q.GateKind.THINK, NONE)))
        self.assertIsNone(Q.gate_params_error(_gate(Q.GateKind.RES_PROBE, PROBE_E)))
        self.assertIn("ProbeParams", Q.gate_params_error(_gate(Q.GateKind.THINK, PROBE_E)))


if __name__ == "__main__":
    unittest.main()
