WITH stays AS (
 SELECT s.subject_id::BIGINT person, s.hadm_id::BIGINT admission,
        s.stay_id::BIGINT stay, s.intime::TIMESTAMP t0,
        s.outtime::TIMESTAMP t_out, t0 + to_hours($hours::BIGINT) cutoff,
        p.anchor_age::INT + YEAR(t0) - p.anchor_year::INT age,
        p.gender sex, p.dod::DATE dod,
        row_number() OVER (PARTITION BY s.subject_id ORDER BY s.intime, s.stay_id) rn
 FROM icustays s JOIN patients p USING (subject_id)
)
SELECT *, CASE WHEN rn > 1 THEN 'Ricovero successivo'
       WHEN age < 18 OR age IS NULL THEN 'Età'
       WHEN t_out IS NULL OR t_out <= cutoff THEN concat('Uscita entro ', $hours, ' h')
       WHEN dod <= cutoff::DATE THEN 'Decesso precoce o ambiguo'
       ELSE 'Incluso' END reason,
       coalesce(dod > cutoff::DATE AND dod <= cutoff::DATE + 30, FALSE)::INT AS target
FROM stays ORDER BY person, rn
