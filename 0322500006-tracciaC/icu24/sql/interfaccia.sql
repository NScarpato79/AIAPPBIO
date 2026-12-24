-- Interfaccia tra gli eventi già filtrati [0,24h) e la query MIT-LCP.
-- Una riga per degenza, nessun accesso all'esito o a esami successivi.
CREATE SCHEMA mimiciv_icu;
CREATE SCHEMA mimiciv_derived;
CREATE VIEW mimiciv_icu.icustays AS
SELECT stay AS stay_id, person AS subject_id, admission AS hadm_id, t0 AS intime FROM eligible;

CREATE VIEW mimiciv_derived.first_day_lab AS
SELECT stay AS stay_id, plt AS platelets_min, creat AS creatinine_max,
       bili AS bilirubin_total_max FROM markers;
CREATE VIEW mimiciv_derived.first_day_gcs AS
SELECT stay AS stay_id, gcs AS gcs_min FROM markers;
CREATE VIEW mimiciv_derived.first_day_vitalsign AS
SELECT stay AS stay_id, "map" AS mbp_min FROM markers;
CREATE VIEW mimiciv_derived.first_day_urine_output AS
SELECT stay AS stay_id, urine AS urineoutput FROM markers;
CREATE VIEW mimiciv_derived.bg AS
SELECT person AS subject_id, t AS charttime, pf AS pao2fio2ratio, 'ART.' AS specimen
FROM gas JOIN eligible USING(stay);
CREATE VIEW mimiciv_derived.ventilation AS
SELECT stay AS stay_id, t AS starttime, stop_at AS endtime, 'InvasiveVent' AS ventilation_status
FROM procedures WHERE code=225792;
CREATE VIEW infusion AS
SELECT stay AS stay_id, t AS starttime, x AS vaso_rate, code FROM drugs
WHERE unit='mcg/kg/min' AND state <> 'Rewritten' AND x > 0;
CREATE VIEW mimiciv_derived.norepinephrine AS SELECT * FROM infusion WHERE code=221906;
CREATE VIEW mimiciv_derived.epinephrine AS SELECT * FROM infusion WHERE code=221289;
CREATE VIEW mimiciv_derived.dopamine AS SELECT * FROM infusion WHERE code=221662;
CREATE VIEW mimiciv_derived.dobutamine AS SELECT * FROM infusion WHERE code=221653;
