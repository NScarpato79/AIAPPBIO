# Estrae le misure cliniche per degenza e calcola la variante Python del SOFA.

import numpy as np
import pandas as pd


def _extreme(events, code, agg, units):
    valid = events.code.eq(code) & events.unit.isin(units) & events.x.ge(0)
    return events[valid].groupby("stay").x.agg(agg)


def organ_data(tables, ids, *, with_gas=False):
    # Una riga per degenza, nello stesso ordine di ids. Con with_gas=True
    # restituisce anche i singoli rapporti PaO2/FiO2 con ora e degenza,
    # necessari alla query SQL per distinguere i periodi di ventilazione.
    ch, labs, dr, ur, vent = [
        tables[n]
        for n in ("chartevents", "labevents", "inputevents", "outputevents", "procedureevents")
    ]
    a = pd.DataFrame(index=ids)
    for name, code, agg, units in [
        ("creat", 50912, "max", ["mg/dL"]),
        ("bili", 50885, "max", ["mg/dL"]),
        ("plt", 51265, "min", ["K/uL"]),
        ("lattato", 50813, "max", ["mmol/L"]),
    ]:
        a[name] = _extreme(labs, code, agg, units)
    a["map"] = (
        ch[ch.code.isin([220052, 220181]) & ch.x.gt(0) & ch.x.le(300) & ch.unit.eq("mmHg")]
        .groupby("stay")
        .x.min()
    )
    gc = ch[ch.code.isin([220739, 223900, 223901])]
    gc = gc.pivot_table(index=["stay", "t"], columns="code", values="x", aggfunc="min").reindex(
        columns=[220739, 223900, 223901]
    )
    valid = gc[220739].between(1, 4) & gc[223900].between(1, 5) & gc[223901].between(1, 6)
    a["gcs"] = gc[valid].sum(axis=1).groupby(level=0).min()
    drugs = dr[dr.unit.eq("mcg/kg/min") & dr.x.gt(0) & dr.state.ne("Rewritten")]
    for name, code in [("na", 221906), ("adr", 221289), ("dopa", 221662), ("dobu", 221653)]:
        a[name] = drugs[drugs.code.eq(code)].groupby("stay").x.max()
    urine = ur[ur.unit.eq("mL") & ur.x.ge(0)].copy()
    urine.loc[urine.code.eq(227488), "x"] *= -1
    total = urine.groupby("stay").x.sum()
    a["urine"] = total[total.ge(0)]
    # PaO2 arteriosa e FiO2 dello stesso prelievo o registrata nelle 4 ore precedenti.
    art = labs[labs.code.eq(52033) & labs.raw.eq("ART.")][["stay", "specimen_id"]].drop_duplicates()
    pa = labs[labs.code.eq(50821) & labs.unit.eq("mm Hg") & labs.x.gt(0)].merge(art)
    fio = labs[labs.code.eq(50816) & labs.unit.eq("%") & labs.x.between(20, 100)]
    same = fio.groupby(["stay", "specimen_id"]).x.max().rename("fi")
    pa = pa.join(same, on=["stay", "specimen_id"])
    bedside = ch[ch.code.eq(223835) & ch.x.between(20, 100)][["stay", "t", "x"]].rename(
        columns={"x": "prev"}
    )
    pa = pd.merge_asof(
        pa.sort_values("t"),
        bedside.sort_values("t"),
        on="t",
        by="stay",
        direction="backward",
        tolerance=pd.Timedelta(hours=4),
    )
    pa["pf"] = 100 * pa.x / pa.fi.fillna(pa.prev)
    pa["key"] = np.arange(len(pa))
    pairs = pa.merge(vent[["stay", "t", "stop_at"]].rename(columns={"t": "begin"}), on="stay")
    support = pairs[pairs.t.ge(pairs.begin) & pairs.t.lt(pairs.stop_at)].key
    pa["support"] = pa.key.isin(support)
    a["pf"] = pa.groupby("stay").pf.min()
    a["pf_vent"] = pa[pa.support].groupby("stay").pf.min()
    if with_gas:
        return a, pa[["stay", "t", "pf"]]
    return a


def sofa_components(a):
    # Variante Python per l'analisi di sensibilità. Per i livelli respiratori
    # 1 e 2 usa il minimo complessivo, anche durante la ventilazione.
    # Il confronto principale usa reference.reference. NaN indica un dato assente.

    def grade(unknown, *rules):
        result = pd.Series(np.select(rules, [4, 3, 2, 1], default=0), index=a.index, dtype=float)
        return result.mask(unknown)

    out = pd.DataFrame(index=a.index)
    out["Respirazione"] = grade(
        a.pf.isna(), a.pf_vent.lt(100), a.pf_vent.lt(200), a.pf.lt(300), a.pf.lt(400)
    )
    out["Coagulazione"] = grade(a.plt.isna(), *(a.plt.lt(n) for n in [20, 50, 100, 150]))
    out["Fegato"] = grade(a.bili.isna(), *(a.bili.ge(n) for n in [12, 6, 2, 1.2]))
    amin = a[["na", "adr"]].max(axis=1)
    out["Circolo"] = grade(
        a[["map", "na", "adr", "dopa", "dobu"]].isna().all(axis=1),
        amin.gt(0.1) | a.dopa.gt(15),
        amin.gt(0) | a.dopa.gt(5),
        a.dobu.gt(0) | a.dopa.gt(0),
        a["map"].lt(70),
    )
    out["SNC"] = grade(a.gcs.isna(), *(a.gcs.lt(n) for n in [6, 10, 13, 15]))
    out["Rene"] = grade(
        a.creat.isna() & a.urine.isna(),
        a.creat.ge(5) | a.urine.lt(200),
        a.creat.ge(3.5) | a.urine.lt(500),
        a.creat.ge(2),
        a.creat.ge(1.2),
    )
    return out
