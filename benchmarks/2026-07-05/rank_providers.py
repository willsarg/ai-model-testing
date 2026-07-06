#!/usr/bin/env python3
"""Rank provider companies by reliability + speed + ZDR/account access, using
everything already in the corpus (results table for real call performance,
zdr_probes for account-access status). Meant to answer "which provider should
I reach for first when troubleshooting or running a big sweep" without
re-deriving it by hand each time -- rerun any time the corpus grows.

Tiers (lower is better):
  0 - Proven reliable at real volume (>=30 calls, <=2% error rate)
  1 - Reliable, less proven (>=5 calls, <=5% error rate)
  2 - Usable, some real issues (>=5 calls, <=15% error rate)
  3 - Flaky or unproven (no ZDR-block evidence, but high error rate or no
      call data at all yet)
  4 - Confirmed ZDR/account blocked (0% of probes came back "ok") -- don't
      bother routing here at all
"""
import argparse
import statistics
from collections import defaultdict

from openrouter_testing.config import DEFAULT_DB_PATH, load_project_env


def collect_stats(con):
    cur = con.cursor()
    cur.execute("select endpoint, status_error, throughput_tps, generation_time_ms from results where endpoint is not null")
    perf = defaultdict(lambda: {"total": 0, "errors": 0, "tps": [], "gen_ms": []})
    for endpoint, status_error, tps, gen_ms in cur.fetchall():
        company = endpoint.split("/")[0]
        d = perf[company]
        d["total"] += 1
        if status_error:
            d["errors"] += 1
        if tps:
            d["tps"].append(tps)
        if gen_ms:
            d["gen_ms"].append(gen_ms)

    cur.execute("select endpoint, status from zdr_probes")
    zdr = defaultdict(lambda: defaultdict(int))
    for endpoint, status in cur.fetchall():
        company = endpoint.split("/")[0]
        zdr[company][status] += 1

    return perf, zdr


def tier_of(total, err_rate, ok_frac):
    if ok_frac is not None and ok_frac == 0:
        return 4
    if total >= 30 and err_rate is not None and err_rate <= 0.02:
        return 0
    if total >= 5 and err_rate is not None and err_rate <= 0.05:
        return 1
    if total >= 5 and err_rate is not None and err_rate <= 0.15:
        return 2
    return 3


def build_ranking(con):
    perf, zdr = collect_stats(con)
    companies = set(perf) | set(zdr)
    rows = []
    for c in companies:
        p = perf.get(c, {"total": 0, "errors": 0, "tps": [], "gen_ms": []})
        z = zdr.get(c, {})
        total_probes = sum(z.values())
        ok_frac = z.get("ok", 0) / total_probes if total_probes else None
        err_rate = p["errors"] / p["total"] if p["total"] else None
        med_tps = statistics.median(p["tps"]) if p["tps"] else None
        med_gen_ms = statistics.median(p["gen_ms"]) if p["gen_ms"] else None
        t = tier_of(p["total"], err_rate, ok_frac)
        rows.append({
            "provider": c, "tier": t, "calls": p["total"], "err_rate": err_rate,
            "median_tps": med_tps, "median_gen_ms": med_gen_ms,
            "zdr_probes": total_probes, "blocked": z.get("blocked", 0), "rate_limited": z.get("rate_limited", 0),
        })
    rows.sort(key=lambda r: (r["tier"], -(r["median_tps"] or 0) if r["tier"] in (0, 1) else 0, r["err_rate"] if r["err_rate"] is not None else 1))
    return rows


def provider_tiers(con):
    """Company -> tier, for use when picking which endpoint to route a new
    model through (see rank_endpoints_for_model)."""
    return {row["provider"]: row["tier"] for row in build_ranking(con)}


def rank_endpoints_for_model(con, model_id):
    """Every endpoint recorded as ZDR-ok for this model, sorted by provider
    tier (best first) so route selection for new benchmark routes prefers
    together/wandb/novita-class providers over unproven or blocked ones,
    instead of picking whichever endpoint discovery happened to list first."""
    tiers = provider_tiers(con)
    cur = con.cursor()
    cur.execute(
        "select endpoint, max_completion_tokens from zdr_probes where model_id=? and status='ok'",
        (model_id,),
    )
    endpoints = []
    for endpoint, max_completion_tokens in cur.fetchall():
        company = endpoint.split("/")[0]
        endpoints.append({
            "endpoint": endpoint,
            "provider": company,
            "tier": tiers.get(company, 3),
            "max_completion_tokens": max_completion_tokens,
        })
    endpoints.sort(key=lambda e: e["tier"])
    return endpoints


def main():
    load_project_env()
    parser = argparse.ArgumentParser()
    parser.add_argument("--sqlite-db", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--model", help="Show ZDR-ok endpoints for this model_id, ranked by provider tier, instead of the full provider table.")
    args = parser.parse_args()

    import sqlite3
    con = sqlite3.connect(args.sqlite_db)
    con.row_factory = sqlite3.Row
    if args.model:
        endpoints = rank_endpoints_for_model(con, args.model)
        con.close()
        if not endpoints:
            print(f"No ZDR-ok endpoints recorded for {args.model}")
            return
        print(f"{'tier':>4} {'endpoint':30}{'max_completion_tokens':>22}")
        for e in endpoints:
            cap = e["max_completion_tokens"] if e["max_completion_tokens"] else "-"
            print(f"{e['tier']:>4} {e['endpoint']:30}{cap:>22}")
        return

    rows = build_ranking(con)
    con.close()

    print(f"{'tier':>4} {'provider':16}{'calls':>7}{'err%':>7}{'med_tps':>9}{'zdr_probes':>12}{'blocked':>9}{'rate_lim':>10}")
    for r in rows:
        err_s = f"{r['err_rate']*100:.1f}" if r["err_rate"] is not None else "-"
        tps_s = f"{r['median_tps']:.1f}" if r["median_tps"] else "-"
        print(f"{r['tier']:>4} {r['provider']:16}{r['calls']:>7}{err_s:>7}{tps_s:>9}{r['zdr_probes']:>12}{r['blocked']:>9}{r['rate_limited']:>10}")


if __name__ == "__main__":
    main()
