"""Central upstream invariant validator for assembled quant/fundamentals bundles."""

from __future__ import annotations

import math
from typing import Any


def validate_bundle(bundle: dict[str, Any]) -> list[str]:
    """Inspect a full_quant_bundle dict before returning to Go and return structured data_quality_warnings."""
    warnings: list[str] = []
    if not isinstance(bundle, dict):
        return ["bundle: expected dict"]

    # 1. Options invariants
    opt = bundle.get("options_iv")
    if isinstance(opt, dict) and opt.get("available") is True:
        atm_iv = opt.get("atm_iv_pct")
        imp_move = opt.get("implied_move_pct")
        if atm_iv is not None and math.isfinite(float(atm_iv)):
            if float(atm_iv) < 5.0 or float(atm_iv) > 300.0:
                warnings.append(
                    f"options.atm_iv_pct: anomalous ATM IV {float(atm_iv):.2f}% outside [5%, 300%] (implied_move={imp_move}%)"
                )
        for key in ("suggested_collar", "suggested_wide_collar"):
            c = opt.get(key)
            if not isinstance(c, dict):
                continue
            call_bid = c.get("call_bid")
            call_mid = c.get("call_price_used") if c.get("call_price_used") is not None else c.get("call_mid")
            put_mid = c.get("put_price_used") if c.get("put_price_used") is not None else c.get("put_mid")
            put_ask = c.get("put_ask")
            if call_bid is not None and float(call_bid) <= 0.0:
                warnings.append(f"options.{key}: call_bid <= 0 ({call_bid})")
            if call_bid is not None and call_mid is not None and float(call_bid) > float(call_mid) + 1e-6:
                warnings.append(f"options.{key}: inverted call quote call_bid ({call_bid}) > call_mid ({call_mid})")
            if put_ask is not None and put_mid is not None and float(put_ask) < float(put_mid) - 1e-6:
                warnings.append(f"options.{key}: inverted put quote put_ask ({put_ask}) < put_mid ({put_mid})")
            net = c.get("net_cost")
            nat = c.get("natural_net_cost")
            if net is not None and nat is not None and float(nat) < float(net) - 0.01:
                warnings.append(f"options.{key}: natural_net_cost ({nat}) < net_cost ({net})")

    # 2. Valuation invariants
    val = bundle.get("valuation")
    if isinstance(val, dict) and "error" not in val:
        is_fin = bool(val.get("is_financial_sector"))
        fx_rate = val.get("fx_rate_applied", 1.0)
        ev = val.get("enterprise_value")
        nd = val.get("info_net_debt")
        ratios = bundle.get("ratios")
        mcap = ratios.get("market_cap") if isinstance(ratios, dict) else None
        if mcap is None and val.get("current_price") and isinstance(val.get("dcf"), dict) and val["dcf"].get("shares"):
            mcap = float(val["current_price"]) * float(val["dcf"]["shares"])
        if (
            not is_fin
            and fx_rate == 1.0
            and ev is not None
            and float(ev) > 0.0
            and mcap is not None
            and float(mcap) > 0.0
            and nd is not None
        ):
            preferred = float(val.get("preferred_stock_bs") or 0.0)
            expected_ev = float(mcap) + float(nd) + preferred
            if expected_ev > 0.0 and abs(float(ev) - expected_ev) / expected_ev > 0.10:
                warnings.append(
                    f"valuation.ev_mismatch: enterprise_value ({float(ev):.0f}) diverges >10% from market_cap + net_debt ({expected_ev:.0f})"
                )

        if val.get("eps_feed_anomaly_flag"):
            warnings.append(f"valuation.eps_feed_anomaly: {val.get('eps_feed_anomaly_note') or 'quarterly EPS feed anomaly'}")
        if val.get("issuance_feed_incomplete"):
            warnings.append(f"valuation.issuance_feed_incomplete: {val.get('common_issuance_audit_note') or 'cash-flow common issuance truncated'}")
        if val.get("earnings_distortion_flag"):
            warnings.append(f"valuation.earnings_distortion: {val.get('earnings_distortion_reason') or 'non-operating earnings distortion'}")
        if val.get("capex_cycle_flag"):
            warnings.append(f"valuation.capex_cycle: capex_to_revenue={val.get('capex_to_revenue_pct')}%")
        if val.get("liquidity_composition_warning"):
            warnings.append(f"valuation.liquidity_composition: {val.get('st_investments_pct_of_cash')}% of cash in short-term investments")

        pm = val.get("peer_multiples")
        target_sym = str(val.get("ticker") or bundle.get("ticker") or "").strip().upper()
        if isinstance(pm, dict):
            seen_peers: set[str] = set()
            for p in pm.get("peers") or []:
                if not isinstance(p, dict):
                    continue
                psym = str(p.get("ticker") or "").strip().upper()
                if psym == target_sym and psym:
                    warnings.append(f"valuation.same_issuer_peer: target {target_sym} appears in peer list")
                if psym in seen_peers and psym:
                    warnings.append(f"valuation.duplicate_peer: {psym} appears multiple times in peer list")
                seen_peers.add(psym)

    return warnings
