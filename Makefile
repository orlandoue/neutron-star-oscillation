# Reproduce all results, figures and the paper.  Windows/Git-Bash or Unix.
# Usage: make all | make test | make results | make figures | make paper
# Without GNU make: python tools/run_make.py --py .venv/Scripts/python all   (same recipes, run with bash)
PY ?= python                  # e.g. make PY=.venv/Scripts/python on Windows
export PYTHONPATH := src
export OMP_NUM_THREADS := 1
RUN = $(PY) -u -m
EOS_MODELS = SLy4 SLy4_L76 SLy4_L106 NL3 FSU2 IUFSU DD2 FSU2wr_0.02 FSU2wr_0.04 FSU2wr_0.06 NL3wr_0.03 NL3wr_0.06
# CompOSE tables (SFHo_tab, DD2_tab) require VIA1_COMPOSE_DIR pointing at the downloaded tables, and TNTYST requires
# VIA1_TNTYST_DIR (see README.md and src/via1/eos/compose.py, rev3_tntyst_table.py for sources and checksums).

.PHONY: all test results bounds eos modes sims gw audit audit-bounds audit-eos audit-modes audit-remnant audit-sims figures paper clean-results

all: test results figures paper

test:
	$(PY) -m pytest -q -rs > results/pytest_output.txt 2>&1; s=$$?; cat results/pytest_output.txt; exit $$s

results: bounds eos modes sims gw audit

bounds:                       # Phases 1-2 (~1-2 h single core)
	$(RUN) via1.bounds.sympy_checks
	$(RUN) via1.bounds.run_thmA
	$(RUN) via1.bounds.run_convergence
	$(RUN) via1.bounds.run_laws
	$(RUN) via1.bounds.run_stategamma
	$(RUN) via1.bounds.run_adversarial
	$(RUN) via1.bounds.run_coupled
	$(RUN) via1.bounds.run_multiharmonic
	$(RUN) via1.bounds.run_nlthermo
	$(RUN) via1.bounds.run_thermal

eos:                          # Phase 3 (~several h; maps per model)
	for m in $(EOS_MODELS); do $(RUN) via1.eos.run_phase3 $$m || exit 1; done
	for m in SFHo_tab DD2_tab; do $(RUN) via1.eos.run_phase3 $$m || exit 1; done   # needs VIA1_COMPOSE_DIR
	for m in SLy4 DD2 FSU2 NL3 SFHo_tab DD2_tab; do $(RUN) via1.eos.make_mode_tables $$m || exit 1; done
	$(RUN) via1.eos.analysis_phase3

modes:                        # Phase 4 (~3-6 h)
	$(RUN) via1.modes.run_modes_eos
	$(RUN) via1.modes.run_dissipative_test --f 0.01 --modes radial --ntau 21 --tag _radial_f0.01
	$(RUN) via1.modes.run_dissipative_test --f 0.05 --modes radial --ntau 13 --tag _radial_f0.05
	$(RUN) via1.modes.run_dissipative_test --f 0.3 --modes radial --ntau 13 --tag _radial_f0.3
	$(RUN) via1.modes.run_dissipative_test --f 1.0 --modes radial --ntau 13 --tag _radial_f1.0
	$(RUN) via1.modes.run_dissipative_test --f 0.01 --modes f --chans 1ch --ntau 9 --N 1001 --tag _fmode_f0.01
	$(RUN) via1.modes.run_dissipative_test --f 0.05 --modes f --chans 1ch --ntau 9 --N 1001 --tag _fmode_f0.05
	$(RUN) via1.modes.run_dissipative_test --f 0.3 --modes f --chans 1ch --ntau 9 --N 1001 --nstep 40 --tag _fmode_f0.3

sims:
	$(RUN) via1.sims.admissibility

# Additional checks and validations. Order follows the data dependencies; each script records its provenance.
audit: audit-bounds audit-eos audit-modes audit-remnant audit-sims audit-summary

audit-bounds:
	$(RUN) via1.bounds.run_revision
	$(RUN) via1.bounds.run_audit_math
	$(RUN) via1.bounds.run_rev3_backreaction
	$(RUN) via1.bounds.run_rev3_bdnk
	$(RUN) via1.bounds.run_rev3_filter
	$(RUN) via1.bounds.run_rev4_math
	$(RUN) via1.bounds.run_rev5_math

audit-eos:
	$(RUN) via1.eos.revision_round1
	$(RUN) via1.eos.fd_convergence
	for m in SLy4 DD2_tab; do $(RUN) via1.eos.zero_scan $$m || exit 1; done
	$(RUN) via1.eos.audit_ah_validate
	$(RUN) via1.eos.audit_shift --conv DD2 SLy4 FSU2 NL3 SLy4_L106
	$(RUN) via1.eos.audit_shift --npemu DD2 SLy4_L106 FSU2
	$(RUN) via1.eos.audit_trapped
	$(RUN) via1.eos.rev3_exotic
	$(RUN) via1.eos.rev3_tntyst_table
	$(RUN) via1.eos.rev3_tntyst_proxy
	$(RUN) via1.eos.rev3_tntyst_independent_check
	$(RUN) via1.eos.rev4_tntyst_npemu
	$(RUN) via1.eos.rev4_tntyst_npemu_independent
	$(RUN) via1.eos.rev4_onsager
	$(RUN) via1.eos.rev4_subsat
	$(RUN) via1.eos.rev4_eos_table
	$(RUN) via1.eos.rev5_shift
	$(RUN) via1.eos.kinetic_grid
	$(RUN) via1.eos.kinetic_response
	$(RUN) via1.eos.kinetic_refine
	$(RUN) via1.eos.kinetic_response --refine
	$(RUN) via1.eos.closure_check
	$(RUN) via1.eos.closure_refine
	$(RUN) via1.eos.closure_stencil
	$(RUN) via1.eos.rev6_shift_compose
	$(RUN) via1.eos.rev7_compose_npemu
	$(RUN) via1.eos.rev5_subsat
	$(RUN) via1.eos.rev5_tntyst_curve

audit-modes:
	$(RUN) via1.modes.run_audit_sequences
	$(RUN) via1.modes.run_boundary_term
	$(RUN) via1.modes.run_dissipative_realistic
	$(RUN) via1.modes.radial_variational
	$(RUN) via1.modes.run_fmode_equilibrium
	$(RUN) via1.modes.cowling_vs_fit
	$(RUN) via1.modes.check_complex_correction
	$(RUN) via1.modes.run_fullgr_fmode
	$(RUN) via1.modes.run_fullgr_dissipative
	for w in norm eta debye debye_check; do $(RUN) via1.modes.run_rev3_qnm_norm $$w || exit 1; done
	$(RUN) via1.modes.rotation_fc
	$(RUN) via1.modes.run_rev4_fullgr_table
	$(RUN) via1.modes.summarise_audit
	$(RUN) via1.modes.rev5_fullgr_dissipative FSU2
	$(RUN) via1.modes.rev5_fullgr_dissipative NL3
	$(RUN) via1.modes.rev5_modes_misc
	$(RUN) via1.modes.rev6_rotation_eigen --validate --run --summary
	$(RUN) via1.modes.rev7_radial_crust

audit-remnant:
	$(RUN) via1.remnant.bar_compression
	$(RUN) via1.remnant.bar_fullgr
	$(RUN) via1.remnant.rev5_bar
	$(RUN) via1.remnant.rev5_bar_cowling_fix

audit-sims:
	$(RUN) via1.sims.limiter_profile
	$(RUN) via1.sims.limiter_micro

audit-summary:                # needs the outputs of audit-eos, audit-modes, audit-remnant, audit-sims and gw
	$(RUN) via1.eos.rev5_table2
	$(RUN) via1.rev3_separate_stress
	$(RUN) via1.rev7_numbers

gw:
	$(RUN) via1.gw.consequences

figures:                      # after `results` (Figs. 2 and 6 read results/eos_rev5_tntyst_curve.csv)
	$(RUN) via1.bounds.figures
	$(RUN) via1.bounds.make_figure
	$(RUN) via1.modes.figures
	$(RUN) via1.eos.analysis_phase3
	$(RUN) via1.sims.limiter_profile --figure
	$(RUN) via1.remnant.bar_compression --figure

paper:                        # single self-contained document (main text + Appendices A-G)
	cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
	# Tectonic (dev machine): cd paper && tectonic -X compile --keep-intermediates main.tex
