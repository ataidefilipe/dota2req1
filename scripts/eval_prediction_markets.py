"""
POC de leitura de APIs públicas de mercados preditivos e exchanges para Dota 2:
- Polymarket Gamma API (tag_id=102366 / series_id=10309 para Dota 2 + CLOB API order book)
- SX Bet API (lista de esportes + mercados ativos)

Uso:
    python scripts/eval_prediction_markets.py
"""
import json
import sys
import time
import requests

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def fetch_polymarket_dota():
    print("\n=== 1. POLYMARKET (Gamma API Dota 2 Series/Tag + CLOB API) ===")
    gamma_url = "https://gamma-api.polymarket.com/events"
    clob_url = "https://clob.polymarket.com"
    session = requests.Session()
    session.headers.update({"User-Agent": "AegisDraft-POC/1.0"})

    dota_events = []
    seen_event_ids = set()
    t0 = time.time()

    # Busca por tag_id=102366 (Dota 2 no /sports) e tag_slug=dota-2 ordenando dos mais recentes
    queries = [
        {"tag_id": "102366", "active": "true", "closed": "false", "order": "startTime", "ascending": "false", "limit": 50},
        {"tag_slug": "dota-2", "active": "true", "closed": "false", "order": "id", "ascending": "false", "limit": 50},
    ]
    for params in queries:
        try:
            resp = session.get(gamma_url, params=params, timeout=15)
            if resp.status_code != 200:
                print(f"[Gamma] HTTP {resp.status_code} para {params}")
                continue
            for ev in resp.json() or []:
                eid = ev.get("id")
                if eid not in seen_event_ids:
                    seen_event_ids.add(eid)
                    dota_events.append(ev)
        except Exception as e:
            print(f"[Gamma] Erro na consulta: {e}")

    # Separar eventos não encerrados / com mercados aceitando ordens
    live_or_upcoming = [ev for ev in dota_events if not ev.get("ended")]
    if not live_or_upcoming:
        live_or_upcoming = dota_events

    elapsed = time.time() - t0
    print(
        f"Latência Gamma: {elapsed:.2f}s | Eventos Dota 2 abertos: {len(dota_events)} "
        f"| Não encerrados (ended=False): {len([e for e in dota_events if not e.get('ended')])}"
    )

    results = []
    for ev in live_or_upcoming[:12]:
        ev_title = ev.get("title")
        ev_start = ev.get("startTime") or ev.get("startDate")
        ev_ended = ev.get("ended")
        ev_live = ev.get("live")
        markets = ev.get("markets") or []
        accepting_markets = [m for m in markets if m.get("acceptingOrders")]
        sample_markets = accepting_markets[:3] if accepting_markets else markets[:2]

        print(f"\n[Evento] {ev_title} (start={ev_start}, live={ev_live}, ended={ev_ended}, mercados={len(markets)}, abertos={len(accepting_markets)})")
        ev_books = []
        for m in sample_markets:
            question = m.get("question")
            outcomes = m.get("outcomes")
            if isinstance(outcomes, str):
                try:
                    outcomes = json.loads(outcomes)
                except Exception:
                    pass
            token_ids = m.get("clobTokenIds")
            if isinstance(token_ids, str):
                try:
                    token_ids = json.loads(token_ids)
                except Exception:
                    token_ids = []

            liq = float(m.get("liquidityNum") or m.get("liquidity") or 0.0)
            vol = float(m.get("volumeNum") or m.get("volume") or 0.0)
            fee_sched = m.get("feeSchedule")

            book_summary = []
            for idx, tid in enumerate((token_ids or [])[:2]):
                try:
                    b_resp = session.get(f"{clob_url}/book", params={"token_id": tid}, timeout=10)
                    if b_resp.status_code == 200:
                        book = b_resp.json()
                        bids = book.get("bids") or []
                        asks = book.get("asks") or []
                        best_bid = max((float(b["price"]) for b in bids), default=None)
                        best_ask = min((float(a["price"]) for a in asks), default=None)
                        bid_depth_usd = sum(float(b["price"]) * float(b["size"]) for b in bids[:5])
                        ask_depth_usd = sum(float(a["price"]) * float(a["size"]) for a in asks[:5])
                        spread = (best_ask - best_bid) if (best_bid is not None and best_ask is not None) else None
                        out_label = outcomes[idx] if isinstance(outcomes, list) and idx < len(outcomes) else f"Token_{idx}"
                        book_summary.append({
                            "outcome": out_label,
                            "best_bid": best_bid,
                            "best_ask": best_ask,
                            "spread": round(spread, 4) if spread is not None else None,
                            "top_depth_usd": round(bid_depth_usd + ask_depth_usd, 2),
                        })
                except Exception as e:
                    print(f"  [CLOB] Erro ao consultar token {tid}: {e}")

            print(f"  - {question} | acceptingOrders={m.get('acceptingOrders')} | Liq=${liq:,.2f} | Vol=${vol:,.2f} | Fee={fee_sched}")
            for b in book_summary:
                impl_odd = f"{1.0/b['best_ask']:.2f}" if b["best_ask"] and b["best_ask"] > 0 else "N/A"
                print(
                    f"      '{b['outcome']}': Bid={b['best_bid']} | Ask={b['best_ask']} "
                    f"(Odd ~{impl_odd}) | Spread={b['spread']} | Top5 Depth=${b['top_depth_usd']:,.2f}"
                )
            ev_books.append({
                "question": question,
                "accepting_orders": m.get("acceptingOrders"),
                "liquidity_usd": round(liq, 2),
                "volume_usd": round(vol, 2),
                "fee_schedule": fee_sched,
                "books": book_summary,
            })

        results.append({
            "event_title": ev_title,
            "start_time": ev_start,
            "live": ev_live,
            "ended": ev_ended,
            "total_markets": len(markets),
            "accepting_markets": len(accepting_markets),
            "markets_sample": ev_books,
        })

    return results


def fetch_sx_bet_dota():
    print("\n=== 2. SX BET (Sports + Active Markets) ===")
    try:
        s_resp = requests.get("https://api.sx.bet/sports", timeout=15)
        sports = s_resp.json().get("data", []) if s_resp.status_code == 200 else []
        print("Esportes disponíveis no SX Bet:", [(s.get("sportId"), s.get("label")) for s in sports])

        esport_ids = [s.get("sportId") for s in sports if "sport" in (s.get("label") or "").lower() or "esport" in (s.get("label") or "").lower() or "gaming" in (s.get("label") or "").lower()]
        dota = []
        for sid in esport_ids:
            m_resp = requests.get("https://api.sx.bet/markets/active", params={"sportId": sid}, timeout=15)
            mkts = m_resp.json().get("data", {}).get("markets", []) if m_resp.status_code == 200 else []
            print(f"  sportId={sid}: {len(mkts)} mercados ativos")
            for m in mkts:
                text = f"{m.get('leagueLabel', '')} {m.get('sportLabel', '')} {m.get('teamOneName', '')}".lower()
                if "dota" in text:
                    dota.append(m)
        print(f"Total Dota 2 no SX Bet: {len(dota)}")
        return {"sports": sports, "dota_markets": dota[:10]}
    except Exception as e:
        print(f"[SX Bet] Erro na consulta: {e}")
        return {"sports": [], "dota_markets": []}


if __name__ == "__main__":
    poly = fetch_polymarket_dota()
    sx = fetch_sx_bet_dota()
    summary = {
        "polymarket_dota_events_count": len(poly),
        "polymarket_events": poly,
        "sx_bet_sports_count": len(sx["sports"]),
        "sx_bet_dota_markets_count": len(sx["dota_markets"]),
    }
    with open("reports/prediction_markets_poc.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\nResumo salvo em reports/prediction_markets_poc.json")
