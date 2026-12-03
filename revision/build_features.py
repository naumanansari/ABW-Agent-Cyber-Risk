"""Build time-ordered ABW features for the UCI log (one row per ticket).
Place the raw file first (not redistributed, see README): raw/incident_event_log.csv
Writes out/uci_feat.pkl. The Mendeley log is analysed per engineer turn by mendeley_turns.py."""
import os, realdata as RD
os.makedirs('out', exist_ok=True)
RAW = os.path.join('raw', 'incident_event_log.csv')
if not os.path.isfile(RAW):
    raise SystemExit('Missing raw file: revision/raw/incident_event_log.csv\n'
                     'Download "Incident management process enriched event log" from the UCI Machine Learning '
                     'Repository (doi:10.24432/C57S4H), unzip it, and place incident_event_log.csv there (see README, section 2).\n'
                     'Run this script from the revision/ folder.')
t, act = RD.load_uci(RAW); RD.build_features(t, act).to_pickle('out/uci_feat.pkl')
print('features written')
