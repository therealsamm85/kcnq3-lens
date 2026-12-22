"""UI string translations. English is the source of truth; other languages fall back to it."""

TRANSLATIONS = {
    # ─── English (source) ──────────────────────────────────────────────────
    "en": {
        # App-level
        "app_title": "🧠 KCNQ3-Lens",
        "app_subtitle": (
            "Quantitative EEG analysis for families of children with rare epilepsies. "
            "Runs entirely on your machine. **Not a medical device.**"
        ),
        "disclaimer_header": "⚠️ Important: read this first",
        "disclaimer_body": (
            "This tool is **not** a medical device, **not** a diagnostic tool, and "
            "**not** a substitute for clinical EEG interpretation by a qualified "
            "neurologist. It surfaces quantitative patterns in EEG recordings that "
            "families and clinicians can discuss together. **Never start, stop, or "
            "modify any treatment based on its output.** All therapeutic decisions "
            "belong to your child's doctor.\n\n"
            "The algorithms are research-grade, not clinically validated. The Nihon "
            "Kohden EEG-1200A reader was reverse-engineered from a single recording "
            "family; other recordings in this format may not parse correctly.\n\n"
            "EEG files are processed entirely on your local machine and never "
            "uploaded. If you use the optional AI interpretation feature, only "
            "derived numerical metrics (not raw EEG) are sent to the chosen API "
            "with your own key."
        ),
        "footer": (
            "KCNQ3-Lens is open source under MIT license. Built by and for the "
            "rare-epilepsy community. Not a medical device. See DISCLAIMER.md."
        ),

        # Sidebar — global
        "sidebar_language": "Language",
        "sidebar_mode": "Analysis mode",
        "mode_quickstart": "🎯 Quick start (recommended)",
        "mode_single": "Single recording (advanced)",
        "mode_compare": "Compare two recordings",

        # Sidebar — recording settings
        "sidebar_recording_settings": "Recording settings",
        "sidebar_age": "Child's age (years)",
        "sidebar_age_help": "Used to look up age-appropriate normative ranges.",
        "sidebar_variant": "Known genetic variant (optional)",
        "sidebar_variant_placeholder": "e.g. KCNQ3 p.Arg227Gln",
        "sidebar_variant_help": (
            "Mentioned in the AI interpretation if provided. No effect on "
            "numerical analyses."
        ),
        "variant_not_sent": (
            "This text does not look like a gene variant (e.g. KCNQ3 "
            "p.Arg227Gln or KCNQ2 c.1234A>G), so it will not be sent to any AI."
        ),
        "sidebar_windows": "Analysis windows",
        "sidebar_windows_caption": (
            "Times below are in seconds from the start of the recording. For "
            "overnight studies, set sleep window to cover the actual sleep period."
        ),
        "wake_start": "Wake window start (s)",
        "wake_end": "Wake window end (s)",
        "sleep_start": "Sleep window start (s)",
        "sleep_end": "Sleep window end (s)",

        # Sidebar — AI
        "sidebar_ai_header": "AI interpretation (optional)",
        "sidebar_ai_caption": (
            "Choose any of the supported LLM providers and supply your own API "
            "key. Only numerical findings are sent; raw EEG never leaves your "
            "machine."
        ),
        "ai_provider": "AI provider",
        "ai_model": "Model",
        "ai_api_key": "{provider} API key",
        "ai_key_link": "🔗 Get a {provider} API key",
        "ai_sdk_missing": "`{package}` is not installed.\n\nRun: `pip install {package}`",

        # File upload
        "step1_header": "1. Load EEG file",
        "step1_header_pre": "1a. Load pre-treatment EEG",
        "step1_header_post": "1b. Load post-treatment EEG",
        "file_picker": "Choose an EEG file",
        "file_picker_help": (
            "Supported: Nihon Kohden .EEG (EEG-1200A), EDF/EDF+, BDF, "
            "BrainVision, EEGLAB"
        ),
        "local_path": "...or enter a local file path (faster for very large recordings)",
        "local_path_help": (
            "If your EEG file is very large (multi-GB), this is faster than "
            "uploading."
        ),
        "reading": "Reading {filename}...",
        "load_error": "Could not read file: {error}",
        "metric_format": "Format",
        "metric_sfreq": "Sampling rate",
        "metric_duration": "Duration",
        "metric_eeg_channels": "EEG channels",
        "channel_layout": "Channel layout",
        "layout_assumed_warning": (
            "⚠ Recording layout assumed: this Nihon Kohden file's header could "
            "not be parsed, so a default layout (200 Hz, 29 channels, fixed "
            "channel names) is used. If the recording used a different sampling "
            "rate or channel set, every result is wrong — compare the sampling "
            "rate, duration and channel list above with the original recording."
        ),

        # Run analyses
        "step2_header": "2. Run analyses",
        "step2_header_compare": "2. Run analyses on both recordings",
        "load_first_message": "Load a file above to run analyses.",
        "load_both_message": "Load both files above to run the comparison.",
        "run_button": "▶ Run all analyses",
        "run_button_compare": "▶ Compare both recordings",
        "progress_topography": "Computing spike topography... (this is the slowest step)",
        "progress_spindles": "Detecting sleep spindles...",
        "progress_background": "Quantifying background power and posterior dominant rhythm...",
        "progress_bursts": "Searching for sustained rhythmic bursts...",
        "progress_morphology": "Classifying spike morphology...",
        "progress_done": "Analyses complete.",
        "analysis_failed": "{analysis} failed: {error}",
        "running_pre": "Analyzing pre-treatment recording...",
        "running_post": "Analyzing post-treatment recording...",

        # Findings tabs
        "step3_header": "3. Findings",
        "step3_header_compare": "3. Comparison",
        "tab_topography": "Topography",
        "tab_spindles": "Sleep spindles",
        "tab_background": "Background",
        "tab_bursts": "Bursts",
        "tab_morphology": "Morphology",
        "tab_raw": "Raw JSON",
        "tab_summary": "Summary",

        # Topography tab
        "topo_header": "Per-channel spike topography",
        "topo_caption": (
            "Higher median kurtosis = more sharp-transient activity on that "
            "channel. Normal background ≈ 3–5. Values >10 indicate epileptiform "
            "activity."
        ),
        "topo_normal_upper": "normal upper",

        # Spindle tab
        "spindle_header": "Sleep spindle density at {channel}",
        "spindle_density": "Density (spindles/min)",
        "spindle_count": "Total spindles detected",
        "spindle_freq": "Peak frequency (Hz)",
        "spindle_below_norm": (
            "Density is **below** the age-typical range ({low}–{high} "
            "spindles/min). Low spindle density can affect sleep-dependent "
            "memory consolidation."
        ),
        "spindle_above_norm": "Density is above the age-typical range ({low}–{high}).",
        "spindle_in_norm": "Density is within the age-typical range ({low}–{high}).",
        "spindle_denominator_n2": (
            "Per minute of N2 sleep ({minutes:.0f} min of automatically staged N2)."
        ),
        "spindle_not_graded": (
            "Per minute of the whole sleep window — no usable N2 staging. The "
            "age range ({low}–{high}) refers to N2 sleep only, so this value is "
            "not graded against it."
        ),
        "spindle_caption": (
            "Spindles are 11–16 Hz transient oscillations critical for memory "
            "consolidation during NREM-2 sleep."
        ),

        # Background tab
        "bg_header": "Background EEG power",
        "bg_pdr": "Posterior dominant rhythm",
        "bg_dar": "Delta / Alpha ratio",
        "bg_pdr_normative": "Age-typical range: {low}–{high} Hz",
        "bg_dar_normative": "Wake: typically < 1.0",
        "bg_severely_slow": (
            "Posterior dominant rhythm is **substantially slower** than "
            "age-typical. This is a marker of cortical immaturity or dysfunction."
        ),
        "bg_mildly_slow": "Posterior dominant rhythm is mildly slower than age-typical.",
        "bg_appropriate": "Posterior dominant rhythm is age-appropriate.",
        "bg_no_pdr": (
            "No posterior dominant rhythm detected: no peak rises above the 1/f "
            "background in the 4–13 Hz band, so no rhythm frequency is graded. "
            "A human EEG reader should confirm."
        ),

        # Bursts tab
        "bursts_header": "Sustained rhythmic bursts on {channel}",
        "bursts_total": "Total bursts (≥3s)",
        "bursts_5s": "Bursts ≥5s",
        "bursts_10s": "Bursts ≥10s",
        "bursts_max": "Longest (s)",
        "bursts_longest_label": "**Longest bursts found:**",
        "bursts_warn_long": (
            "Found **{count} bursts of 10 seconds or longer**. These may "
            "represent subclinical electrographic events and are worth "
            "discussing with your child's neurologist."
        ),

        # Morphology tab
        "morph_header": "Spike morphology on {channel}",
        "morph_simple": "Simple spikes (<70ms)",
        "morph_sharp": "Sharp waves (70–200ms)",
        "morph_complex": "Complex spike-wave (≥200ms)",
        "morph_events": "**Events detected:** {n} ({rate:.1f}/min)",
        "morph_polyspike": "**Polyspike fraction:** {pct:.0f}% (events <250ms apart)",
        "morph_complex_classification": (
            "Majority of events are **complex spike-wave** complexes. This "
            "morphology is associated with atypical absence / CSWS spectrum."
        ),
        "morph_simple_classification": (
            "Majority of events are **simple spikes**. This morphology is "
            "associated with classic focal patterns (e.g., Rolandic)."
        ),
        "morph_mixed": "Mixed spike morphology.",

        # Raw JSON tab
        "raw_header": "Raw analysis output (JSON)",
        "raw_caption": "Download this and share it with your doctor if helpful.",
        "raw_download": "💾 Download findings as JSON",

        # AI interpretation
        "step4_header": "4. AI interpretation (optional)",
        "ai_need_key": (
            "Enter your **{provider}** API key in the sidebar to enable "
            "plain-language interpretation. Only numerical metrics are sent — "
            "raw EEG never leaves your machine."
        ),
        "ai_sdk_needed": (
            "The `{package}` package is not installed. Run "
            "`pip install {package}` in your terminal, then restart the app."
        ),
        "ai_generate_button": "🤖 Generate interpretation with {provider}",
        "ai_thinking": "Asking {provider} to interpret the findings...",
        "ai_failed": "AI interpretation failed: {error}",
        "ai_generated_by": "_Generated by {provider}_",
        "ai_download_md": "💾 Download interpretation as Markdown",

        # Comparison view
        "compare_summary_header": "What changed between the two recordings",
        "compare_metric_pre": "Pre",
        "compare_metric_post": "Post",
        "compare_metric_change": "Change",
        "compare_label_topography": "Spike topography",
        "compare_label_spindles": "Sleep spindle density",
        "compare_label_background": "Background slowing",
        "compare_label_bursts": "Sustained bursts",
        "compare_label_morphology": "Spike morphology",
        "compare_no_change": "no change",
        "compare_improved": "↓ improved",
        "compare_worsened": "↑ worsened",
        "compare_increased": "↑ increased",
        "compare_decreased": "↓ decreased",
        "compare_unchanged": "≈ unchanged",
        "compare_ai_button": "🤖 Generate change interpretation with {provider}",
        "compare_ai_caption": (
            "The AI will compare pre- and post-treatment numbers and explain "
            "what likely matters clinically."
        ),

        # PDF reports
        "pdf_header": "5. PDF reports",
        "pdf_caption": (
            "Generate a printable summary. Two versions: doctor (technical detail) "
            "and parent (plain language)."
        ),
        "pdf_doctor_button": "📄 Download doctor report (PDF)",
        "pdf_parent_button": "📄 Download parent report (PDF)",

        "tab_time_of_night": "Time of night",
        "topomap_title": "Spike-activity topography (median kurtosis)",
        "topomap_caption": (
            "Hot spots show where epileptiform activity concentrates. "
            "Reds = more activity; blues = less. Cz/Pz redness suggests "
            "midline central-parietal involvement (SMA / speech-motor network)."
        ),
        "ton_header": "Spike burden across the night",
        "ton_caption": (
            "Spike count per minute in each 30-minute window. Peaks during "
            "the first NREM cycle (typically 1–3 hours after sleep onset) "
            "are characteristic of sleep-activated patterns like CSWS/ESES."
        ),
        "ton_peak_label": "Peak: {peak:.1f}/min at {hours:.1f}h",

        # Auto sleep detection
        "auto_detect_button": "🔍 Auto-detect sleep window",
        "auto_detect_success": (
            "Detected sleep window: {start:.1f}h–{end:.1f}h "
            "({duration:.1f}h, confidence: {conf})"
        ),
        "auto_detect_success_clock": (
            "✓ Night sleep: {clock_start} → {clock_end} "
            "({duration:.1f}h, confidence: {conf})"
        ),
        "auto_detect_secondary_block": (
            "ℹ {kind}: {clock_start} → {clock_end} ({duration:.1f}h)"
        ),
        "auto_detect_acclim_warning": (
            "⚠ Acclimatization: first {end_h:.1f}h flagged as likely quiet wake "
            "({clock_end}) — YASA may have misclassified this as sleep (N3). "
            "This is a best-effort heuristic, not a clinical finding."
        ),
        "auto_detect_allday_tip": (
            "💡 Long recording detected. Click 'Auto-detect' to find the night "
            "sleep window and flag possible quiet-wake misclassification at start."
        ),
        "auto_detect_low_conf": (
            "⚠ Low confidence — please verify the detected window manually. "
            "Overnight recordings with heavy artifact or unusual sleep "
            "architecture can confuse the heuristic."
        ),
        "auto_detect_failed": "Auto-detect failed: {error}",
        # Clock-time help text for sidebar number inputs
        "clock_time_help": "= {clock} ({h}h {m}min from recording start)",
        # All-day recording banner (shown in single mode for recordings > 16h)
        "allday_recording_banner": (
            "⚠ This is a long recording (>16h). For accurate analysis, "
            "click **Auto-detect sleep** in the sidebar — it will find the "
            "night sleep window and flag any quiet-wake epochs that YASA may "
            "have misclassified as sleep."
        ),

        # Quality control
        "tab_quality": "Quality",
        "qc_header": "Recording quality",
        "qc_grade": "Overall grade",
        "qc_usable_epochs": "Usable epochs",
        "qc_good_channels": "Good channels",
        "qc_flagged_channels_label": "Flagged channels:",
        "qc_no_warnings": "No quality concerns detected.",

        # Insights
        "tab_insights": "🧭 Insights",
        "insights_header": "Proactive insights",
        "insights_caption": (
            "Rule-based interpretation of the findings. Highlights affected "
            "brain networks, possible clinical patterns, and cross-modal "
            "observations. All deterministic — no AI used here."
        ),
        "insights_anatomy_header": "Affected brain regions",
        "insights_anatomy_caption": (
            "Top channels with highest epileptiform activity, mapped to "
            "their underlying brain regions and functional networks."
        ),
        "insights_top_networks_header": "Top affected functional networks",
        "insights_artifact_warning": (
            "⚠ Note: {channels} are frontal-pole electrodes which can be "
            "affected by eye-blink artifact. Their elevated activity should "
            "be interpreted cautiously."
        ),
        "insights_patterns_header": "Possible clinical patterns",
        "insights_patterns_caption": (
            "Pattern matches based on combinations of findings. **These are "
            "NOT diagnoses** — they are starting points for discussion with "
            "your child's neurologist."
        ),
        "insights_pattern_criteria_met": "Criteria met ({n}/{total}):",
        "insights_pattern_questions": "Questions worth asking the doctor:",
        "insights_cross_modal_header": "Cross-modal observations",
        "insights_cross_modal_caption": (
            "Combinations of findings that imply more than each finding alone."
        ),
        "insights_no_patterns": (
            "No clinical patterns matched at the moderate-confidence threshold. "
            "This could mean the findings are within normal range, or the "
            "pattern library doesn't yet cover this presentation."
        ),
        "insights_patterns_locked": (
            "Clinical pattern matching (syndrome names, treatment and therapy "
            "questions) is withheld in this version until the underlying "
            "measurement is clinically validated. The numbers above are "
            "screening measurements only."
        ),

        # v0.5: clinical-grade metrics
        "tab_clinical": "Clinical",
        "clinical_header": "Clinical-grade metrics (v0.5)",
        "clinical_caption": (
            "Numbers that clinicians specifically look for: formal SWI per "
            "sleep stage, wake-vs-sleep activation factor, and spike spread "
            "pattern."
        ),
        "swi_header": "Spike-Wave Index (per sleep stage)",
        "swi_caption": (
            "SWI = % of each sleep stage occupied by continuous spike-wave "
            "activity. CSWS / ESES criterion (Tassinari): N3 SWI ≥ 85%."
        ),
        "swi_csws_met": "⚠ CSWS criterion is **MET** (N3 SWI ≥ {threshold}%)",
        "swi_csws_not_met": "CSWS criterion not met.",
        "state_split_header": "Wake vs sleep spike-rate split",
        "state_split_caption": (
            "Separate spike-rate calculations per state. Activation factor "
            "(NREM/wake) ≥ 3 indicates sleep activation; ≥ 10 is dramatic."
        ),
        "synchrony_header": "Bilateral synchrony / spread pattern",
        "synchrony_caption": (
            "How each detected spike spreads across the scalp."
        ),
        "sleep_stages_header": "Sleep architecture",
        "sleep_stages_caption": (
            "Heuristic stage classification. YASA's model is trained on "
            "adult PSG, so pediatric output is approximate."
        ),
        "staging_not_possible": (
            "Sleep staging was not possible: no usable central channel "
            "(C4/C3/Cz/Fz missing or flat). Stage-based results — sleep "
            "architecture, sleep activation, per-stage rates — are not computed."
        ),

        # v0.18.0: Advanced (Tier-2) analyses tab
        "tab_advanced": "Advanced analyses",

        # Slow waves
        "sw_header": "Slow-wave oscillations (NREM marker)",
        "sw_caption": (
            "Slow oscillations (0.5–2 Hz, ≥75 µV) are a marker of deep NREM "
            "sleep. They reflect cortical down/up-state cycling and are coupled "
            "to memory consolidation. Density is descriptive — no normative "
            "thresholds are applied."
        ),
        "sw_density": "Density (/min)",
        "sw_count": "Slow waves detected",
        "sw_amplitude": "Mean amplitude (µV p-p)",
        "sw_duration": "Mean duration (s)",
        "sw_slope": "Mean slope (µV/s)",
        "sw_notes_label": "Notes:",
        "sw_unavailable": "Slow-wave analysis not available for this recording.",

        # HFO ripples
        "hfo_header": "HFO ripples (80–250 Hz)",
        "hfo_caption": (
            "High-frequency oscillations in the ripple band (80–250 Hz). "
            "Detected using the Staba energy-threshold method on NREM epochs. "
            "HFOs on spikes are a marker of the seizure-onset zone in focal "
            "epilepsies. **Requires ≥1 kHz sample rate.** Descriptive only."
        ),
        "hfo_unavailable": "HFO detection requires ≥1 kHz sample rate ({sfreq:.0f} Hz recorded).",
        "hfo_unavailable_generic": "HFO detection not available for this recording.",
        "hfo_rate_nrem": "NREM rate (/min)",
        "hfo_total": "Total ripples",
        "hfo_isolated": "Isolated",
        "hfo_on_spike": "On spike",
        "hfo_duration": "Median duration (ms)",
        "hfo_freq": "Median peak freq (Hz)",
        "hfo_on_spike_pct": "On-spike fraction: {pct:.0f}%",

        # SO–spindle coupling
        "coupling_header": "SO–spindle coupling",
        "coupling_caption": (
            "Measures whether sleep spindles preferentially occur at a specific "
            "phase of slow oscillations — a signature of active memory "
            "consolidation. PLV (phase-locking value) ranges 0–1; higher = "
            "stronger coupling. Rayleigh test p < 0.05 indicates non-uniform "
            "phase distribution. **Descriptive only.**"
        ),
        "coupling_unavailable": "Coupling analysis not available: {reason}",
        "coupling_plv": "PLV (coupling strength)",
        "coupling_phase": "Preferred phase (°)",
        "coupling_rayleigh_p": "Rayleigh p-value",
        "coupling_n_spindles": "Total spindles",
        "coupling_n_so": "Slow oscillations",
        "coupling_n_coupled": "Spindles in SO window",
        "coupling_significant": "✓ Coupling statistically significant (Rayleigh p < 0.05)",
        "coupling_nonsignificant": "No significant phase preference detected (Rayleigh p ≥ 0.05).",

        # IED ML
        "ied_header": "Automated IED detection",
        "ied_caption": (
            "Ensemble heuristic detector (morphology template + amplitude rule). "
            "IED rate (/min) and NREM rate (/min) are descriptive. "
            "Agreement with the morphology detector provides a cross-check. "
            "**Not clinically validated — discuss results with a neurologist.**"
        ),
        "ied_rate": "IED rate (/min)",
        "ied_count": "IED candidates",
        "ied_nrem_rate": "NREM rate (/min)",
        "ied_agreement": "Agreement with morphology",
        "ied_rolandic": "Likely rolandic-benign",
        "ied_confidence_header": "Confidence breakdown",
        "ied_per_channel_header": "Rate by channel (/min)",
        "ied_age_flag_drift": "⚠ Age-appropriateness: drift warning — pediatric rules applied cautiously.",
        "ied_age_flag_untested": "ℹ Age-appropriateness: age range untested against normative data.",
        "ied_unavailable": "IED detection not available for this recording.",

        # v0.18.1: bipolar montage block
        "bipolar_block_header": (
            "Bipolar montage detected — analyses blocked"
        ),
        "bipolar_block_body": (
            "This file uses **bipolar derivations** (e.g. `{examples}`). "
            "KCNQ3-Lens analyses (topography, morphology, HFO, coupling, IED) "
            "assume **monopolar referenced** data — running them on bipolar "
            "channels produces scientifically wrong results, so the analyses "
            "have been blocked.\n\n"
            "**What to do:**\n"
            "- If your EEG system recorded monopolar data, re-export it with a "
            "common reference (e.g. average, linked-ears, Cz).\n"
            "- If you only have bipolar data, this tool cannot analyse it; "
            "consider re-recording or use the original raw monopolar file."
        ),
    },

    # ─── German ────────────────────────────────────────────────────────────
    "de": {
        "app_title": "🧠 KCNQ3-Lens",
        "app_subtitle": (
            "Quantitative EEG-Analyse für Familien von Kindern mit seltenen "
            "Epilepsien. Läuft komplett lokal. **Kein Medizinprodukt.**"
        ),
        "disclaimer_header": "⚠️ Wichtig: bitte zuerst lesen",
        "disclaimer_body": (
            "Dieses Werkzeug ist **kein** Medizinprodukt, **kein** "
            "Diagnose-Tool und **kein** Ersatz für die klinische "
            "EEG-Beurteilung durch eine qualifizierte Neurologin oder einen "
            "qualifizierten Neurologen. Es macht quantitative Muster in EEG-"
            "Aufnahmen sichtbar, die Familien und Ärztinnen/Ärzte gemeinsam "
            "besprechen können. **Beginnen, stoppen oder verändern Sie niemals "
            "eine Therapie auf Basis dieses Tools.** Alle therapeutischen "
            "Entscheidungen liegen bei der behandelnden Ärztin bzw. dem "
            "behandelnden Arzt.\n\n"
            "Die Algorithmen sind forschungsnah, nicht klinisch validiert. Der "
            "Nihon-Kohden-EEG-1200A-Reader wurde anhand einer einzelnen "
            "Aufnahme-Familie reverse-engineered; andere Aufnahmen in diesem "
            "Format können abweichend sein.\n\n"
            "EEG-Dateien werden vollständig lokal verarbeitet und nie "
            "hochgeladen. Wenn Sie die optionale KI-Interpretation nutzen, "
            "werden nur abgeleitete numerische Werte (kein Roh-EEG) an die "
            "gewählte API mit Ihrem eigenen Schlüssel gesendet."
        ),
        "footer": (
            "KCNQ3-Lens ist Open Source unter MIT-Lizenz. Gebaut von und für "
            "die Seltene-Epilepsien-Community. Kein Medizinprodukt. Siehe "
            "DISCLAIMER.md."
        ),

        "sidebar_language": "Sprache",
        "sidebar_mode": "Analyse-Modus",
        "mode_quickstart": "🎯 Schnellstart (empfohlen)",
        "mode_single": "Einzelne Aufnahme (erweitert)",
        "mode_compare": "Zwei Aufnahmen vergleichen",

        "sidebar_recording_settings": "Aufnahme-Einstellungen",
        "sidebar_age": "Alter des Kindes (Jahre)",
        "sidebar_age_help": (
            "Wird verwendet, um altersangemessene Normalbereiche heranzuziehen."
        ),
        "sidebar_variant": "Bekannte genetische Variante (optional)",
        "sidebar_variant_placeholder": "z.B. KCNQ3 p.Arg227Gln",
        "sidebar_variant_help": (
            "Wird in der KI-Interpretation erwähnt, falls angegeben. Hat "
            "keinen Einfluss auf die numerischen Analysen."
        ),
        "variant_not_sent": (
            "Dieser Text sieht nicht wie eine Genvariante aus (z.B. KCNQ3 "
            "p.Arg227Gln oder KCNQ2 c.1234A>G) und wird daher an keine KI "
            "gesendet."
        ),
        "sidebar_windows": "Analyse-Zeitfenster",
        "sidebar_windows_caption": (
            "Zeiten unten in Sekunden ab Aufnahmebeginn. Bei Übernacht-"
            "Aufnahmen das Schlaf-Fenster auf die tatsächliche Schlafzeit "
            "setzen."
        ),
        "wake_start": "Wach-Fenster Start (s)",
        "wake_end": "Wach-Fenster Ende (s)",
        "sleep_start": "Schlaf-Fenster Start (s)",
        "sleep_end": "Schlaf-Fenster Ende (s)",

        "sidebar_ai_header": "KI-Interpretation (optional)",
        "sidebar_ai_caption": (
            "Wählen Sie einen der unterstützten LLM-Anbieter und geben Sie "
            "Ihren eigenen API-Schlüssel ein. Es werden nur numerische "
            "Befunde gesendet; Roh-EEG verlässt Ihren Computer nie."
        ),
        "ai_provider": "KI-Anbieter",
        "ai_model": "Modell",
        "ai_api_key": "{provider} API-Schlüssel",
        "ai_key_link": "🔗 {provider} API-Schlüssel beantragen",
        "ai_sdk_missing": (
            "`{package}` ist nicht installiert.\n\nAusführen: "
            "`pip install {package}`"
        ),

        "step1_header": "1. EEG-Datei laden",
        "step1_header_pre": "1a. Vor-Behandlungs-EEG laden",
        "step1_header_post": "1b. Nach-Behandlungs-EEG laden",
        "file_picker": "EEG-Datei auswählen",
        "file_picker_help": (
            "Unterstützt: Nihon Kohden .EEG (EEG-1200A), EDF/EDF+, BDF, "
            "BrainVision, EEGLAB"
        ),
        "local_path": (
            "...oder lokalen Dateipfad angeben (schneller bei sehr großen "
            "Aufnahmen)"
        ),
        "local_path_help": (
            "Bei sehr großen EEG-Dateien (mehrere GB) schneller als das "
            "Hochladen."
        ),
        "reading": "Lese {filename} ein...",
        "load_error": "Datei konnte nicht gelesen werden: {error}",
        "metric_format": "Format",
        "metric_sfreq": "Abtastrate",
        "metric_duration": "Dauer",
        "metric_eeg_channels": "EEG-Kanäle",
        "channel_layout": "Kanal-Layout",
        "layout_assumed_warning": (
            "⚠ Aufnahme-Layout angenommen: Der Header dieser Nihon-Kohden-Datei "
            "konnte nicht gelesen werden, daher wird ein Standard-Layout (200 Hz, "
            "29 Kanäle, feste Kanalnamen) verwendet. Hatte die Aufnahme eine "
            "andere Abtastrate oder andere Kanäle, sind alle Ergebnisse falsch — "
            "bitte Abtastrate, Dauer und Kanalliste oben mit der Original-"
            "Aufnahme vergleichen."
        ),

        "step2_header": "2. Analysen ausführen",
        "step2_header_compare": "2. Analysen für beide Aufnahmen ausführen",
        "load_first_message": "Datei oben laden, um die Analysen zu starten.",
        "load_both_message": (
            "Beide Dateien oben laden, um den Vergleich zu starten."
        ),
        "run_button": "▶ Alle Analysen ausführen",
        "run_button_compare": "▶ Beide Aufnahmen vergleichen",
        "progress_topography": (
            "Berechne Spike-Topographie... (langsamster Schritt)"
        ),
        "progress_spindles": "Erkenne Schlafspindeln...",
        "progress_background": (
            "Quantifiziere Hintergrund-Leistung und posteriore Grundaktivität..."
        ),
        "progress_bursts": "Suche nach anhaltenden rhythmischen Bursts...",
        "progress_morphology": "Klassifiziere Spike-Morphologie...",
        "progress_done": "Analysen abgeschlossen.",
        "analysis_failed": "{analysis} fehlgeschlagen: {error}",
        "running_pre": "Analysiere Vor-Behandlungs-Aufnahme...",
        "running_post": "Analysiere Nach-Behandlungs-Aufnahme...",

        "step3_header": "3. Befunde",
        "step3_header_compare": "3. Vergleich",
        "tab_topography": "Topographie",
        "tab_spindles": "Schlafspindeln",
        "tab_background": "Hintergrund",
        "tab_bursts": "Bursts",
        "tab_morphology": "Morphologie",
        "tab_raw": "JSON (roh)",
        "tab_summary": "Übersicht",

        "topo_header": "Per-Kanal Spike-Topographie",
        "topo_caption": (
            "Höhere mediane Kurtosis = mehr scharfe Transienten auf diesem "
            "Kanal. Normaler Hintergrund ≈ 3–5. Werte >10 deuten auf "
            "epileptiforme Aktivität hin."
        ),
        "topo_normal_upper": "Normalbereich-Obergrenze",

        "spindle_header": "Schlafspindel-Dichte auf {channel}",
        "spindle_density": "Dichte (Spindeln/min)",
        "spindle_count": "Spindeln gesamt",
        "spindle_freq": "Spitzenfrequenz (Hz)",
        "spindle_below_norm": (
            "Dichte ist **unterhalb** des altersangemessenen Bereichs "
            "({low}–{high} Spindeln/min). Niedrige Spindel-Dichte kann die "
            "schlafabhängige Gedächtniskonsolidierung beeinträchtigen."
        ),
        "spindle_above_norm": (
            "Dichte ist oberhalb des altersangemessenen Bereichs "
            "({low}–{high})."
        ),
        "spindle_in_norm": (
            "Dichte liegt im altersangemessenen Bereich ({low}–{high})."
        ),
        "spindle_denominator_n2": (
            "Pro Minute N2-Schlaf ({minutes:.0f} min automatisch bestimmter N2-Schlaf)."
        ),
        "spindle_not_graded": (
            "Pro Minute des gesamten Schlaffensters — keine verwertbare "
            "N2-Stadienbestimmung. Der Altersbereich ({low}–{high}) gilt nur "
            "für N2-Schlaf, daher wird dieser Wert nicht daran bewertet."
        ),
        "spindle_caption": (
            "Spindeln sind 11–16 Hz transiente Oszillationen, kritisch für "
            "Gedächtniskonsolidierung im NREM-2-Schlaf."
        ),

        "bg_header": "Hintergrund-EEG-Leistung",
        "bg_pdr": "Posteriore Grundaktivität",
        "bg_dar": "Delta/Alpha-Quotient",
        "bg_pdr_normative": "Altersangemessener Bereich: {low}–{high} Hz",
        "bg_dar_normative": "Wach: typischerweise < 1.0",
        "bg_severely_slow": (
            "Posteriore Grundaktivität ist **deutlich langsamer** als "
            "altersangemessen. Marker für kortikale Unreife oder Dysfunktion."
        ),
        "bg_mildly_slow": (
            "Posteriore Grundaktivität leicht langsamer als altersangemessen."
        ),
        "bg_appropriate": (
            "Posteriore Grundaktivität ist altersangemessen."
        ),
        "bg_no_pdr": (
            "Keine posteriore Grundaktivität erkennbar: Im Bereich 4–13 Hz hebt "
            "sich kein Gipfel über den 1/f-Hintergrund, daher wird keine "
            "Frequenz bewertet. Bitte durch eine EEG-Befunderin / einen "
            "EEG-Befunder bestätigen lassen."
        ),

        "bursts_header": "Anhaltende rhythmische Bursts auf {channel}",
        "bursts_total": "Bursts gesamt (≥3s)",
        "bursts_5s": "Bursts ≥5s",
        "bursts_10s": "Bursts ≥10s",
        "bursts_max": "Längster (s)",
        "bursts_longest_label": "**Längste gefundene Bursts:**",
        "bursts_warn_long": (
            "**{count} Bursts ≥10 Sekunden** gefunden. Können subklinische "
            "elektrographische Ereignisse darstellen — mit dem behandelnden "
            "Neuropädiater besprechen."
        ),

        "morph_header": "Spike-Morphologie auf {channel}",
        "morph_simple": "Einfache Spikes (<70ms)",
        "morph_sharp": "Sharp Waves (70–200ms)",
        "morph_complex": "Komplexe Spike-Wave (≥200ms)",
        "morph_events": "**Erkannte Ereignisse:** {n} ({rate:.1f}/min)",
        "morph_polyspike": (
            "**Polyspike-Anteil:** {pct:.0f}% (Ereignisse <250ms entfernt)"
        ),
        "morph_complex_classification": (
            "Mehrheit der Ereignisse sind **komplexe Spike-Wave**-Komplexe. "
            "Morphologie passt zu atypischen Absencen / CSWS-Spektrum."
        ),
        "morph_simple_classification": (
            "Mehrheit der Ereignisse sind **einfache Spikes**. Morphologie "
            "passt zu klassischen fokalen Mustern (z.B. Rolandic)."
        ),
        "morph_mixed": "Gemischte Spike-Morphologie.",

        "raw_header": "Roh-Analyse-Output (JSON)",
        "raw_caption": (
            "Herunterladen und ggf. mit dem Arzt teilen."
        ),
        "raw_download": "💾 Befunde als JSON herunterladen",

        "step4_header": "4. KI-Interpretation (optional)",
        "ai_need_key": (
            "Geben Sie Ihren **{provider}** API-Schlüssel in der Seitenleiste "
            "ein, um eine verständliche Interpretation zu erhalten. Es werden "
            "nur numerische Befunde gesendet — Roh-EEG verlässt Ihren "
            "Computer nie."
        ),
        "ai_sdk_needed": (
            "Das Paket `{package}` ist nicht installiert. Im Terminal "
            "ausführen: `pip install {package}`, dann App neu starten."
        ),
        "ai_generate_button": "🤖 Interpretation mit {provider} erzeugen",
        "ai_thinking": "{provider} interpretiert die Befunde...",
        "ai_failed": "KI-Interpretation fehlgeschlagen: {error}",
        "ai_generated_by": "_Erzeugt von {provider}_",
        "ai_download_md": "💾 Interpretation als Markdown herunterladen",

        "compare_summary_header": "Was sich zwischen den beiden Aufnahmen verändert hat",
        "compare_metric_pre": "Vorher",
        "compare_metric_post": "Nachher",
        "compare_metric_change": "Veränderung",
        "compare_label_topography": "Spike-Topographie",
        "compare_label_spindles": "Schlafspindel-Dichte",
        "compare_label_background": "Hintergrund-Verlangsamung",
        "compare_label_bursts": "Anhaltende Bursts",
        "compare_label_morphology": "Spike-Morphologie",
        "compare_no_change": "keine Veränderung",
        "compare_improved": "↓ verbessert",
        "compare_worsened": "↑ verschlechtert",
        "compare_increased": "↑ erhöht",
        "compare_decreased": "↓ gesunken",
        "compare_unchanged": "≈ unverändert",
        "compare_ai_button": "🤖 Veränderungs-Interpretation mit {provider}",
        "compare_ai_caption": (
            "Die KI vergleicht die Zahlen vor und nach Behandlung und erklärt, "
            "was klinisch wahrscheinlich relevant ist."
        ),

        "pdf_header": "5. PDF-Berichte",
        "pdf_caption": (
            "Druckfähige Zusammenfassung erstellen. Zwei Versionen: für die "
            "Ärztin / den Arzt (technisch) und für Eltern (verständlich)."
        ),
        "pdf_doctor_button": "📄 Arzt-Bericht herunterladen (PDF)",
        "pdf_parent_button": "📄 Eltern-Bericht herunterladen (PDF)",

        "tab_time_of_night": "Tagesverlauf",
        "topomap_title": "Spike-Aktivitäts-Topographie (mediane Kurtosis)",
        "topomap_caption": (
            "Heiße Stellen zeigen, wo epileptiforme Aktivität konzentriert ist. "
            "Rot = mehr Aktivität, Blau = weniger. Cz/Pz-Rot deutet auf "
            "zentro-parietale Mittellinien-Beteiligung (SMA / Sprechmotor-Netzwerk)."
        ),
        "ton_header": "Spike-Belastung über die Nacht",
        "ton_caption": (
            "Spike-Anzahl pro Minute in 30-Minuten-Fenstern. Spitzen im ersten "
            "NREM-Zyklus (typischerweise 1–3 Stunden nach Schlafbeginn) sind "
            "charakteristisch für schlaf-aktivierte Muster wie CSWS/ESES."
        ),
        "ton_peak_label": "Spitze: {peak:.1f}/min bei {hours:.1f}h",

        "auto_detect_button": "🔍 Schlaf-Fenster automatisch erkennen",
        "auto_detect_success": (
            "Erkanntes Schlaf-Fenster: {start:.1f}h–{end:.1f}h "
            "({duration:.1f}h, Konfidenz: {conf})"
        ),
        "auto_detect_success_clock": (
            "✓ Nachtschlaf: {clock_start} → {clock_end} "
            "({duration:.1f}h, Konfidenz: {conf})"
        ),
        "auto_detect_secondary_block": (
            "ℹ {kind}: {clock_start} → {clock_end} ({duration:.1f}h)"
        ),
        "auto_detect_acclim_warning": (
            "⚠ Akklimatisierung: erste {end_h:.1f}h als wahrscheinlich waches "
            "Eingewöhnen markiert ({clock_end}) — YASA hat diese Zeit möglicherweise "
            "als Schlaf (N3) fehlklassifiziert. Best-effort-Heuristik, "
            "kein klinischer Befund."
        ),
        "auto_detect_allday_tip": (
            "💡 Lange Aufnahme erkannt. 'Auto-erkennen' klicken, um das "
            "Nacht-Schlaf-Fenster zu finden und mögliche Fehlklassifikation "
            "von ruhigem Wachen am Anfang zu markieren."
        ),
        "auto_detect_low_conf": (
            "⚠ Niedrige Konfidenz — bitte das erkannte Fenster manuell prüfen. "
            "Übernacht-Aufnahmen mit viel Artefakt oder ungewöhnlicher "
            "Schlafarchitektur können die Heuristik verwirren."
        ),
        "auto_detect_failed": "Auto-Erkennung fehlgeschlagen: {error}",
        "clock_time_help": "= {clock} ({h}h {m}min nach Aufnahme-Start)",
        "allday_recording_banner": (
            "⚠ Lange Aufnahme (>16h). Für genaue Analyse bitte **Schlaf "
            "automatisch erkennen** in der Seitenleiste klicken — findet das "
            "Nacht-Schlaf-Fenster und markiert Epochen, die YASA fälschlicherweise "
            "als Schlaf klassifiziert haben könnte."
        ),

        "tab_quality": "Qualität",
        "qc_header": "Aufnahme-Qualität",
        "qc_grade": "Gesamt-Note",
        "qc_usable_epochs": "Nutzbare Epochen",
        "qc_good_channels": "Saubere Kanäle",
        "qc_flagged_channels_label": "Markierte Kanäle:",
        "qc_no_warnings": "Keine Qualitäts-Probleme erkannt.",

        "tab_insights": "🧭 Insights",
        "insights_header": "Proaktive Insights",
        "insights_caption": (
            "Regelbasierte Interpretation der Befunde. Zeigt betroffene "
            "Hirn-Netzwerke, mögliche klinische Muster und cross-modale "
            "Beobachtungen. Alles deterministisch — keine KI hier."
        ),
        "insights_anatomy_header": "Betroffene Hirnregionen",
        "insights_anatomy_caption": (
            "Top-Kanäle mit höchster epileptiformer Aktivität, übersetzt in "
            "die zugrundeliegenden Hirnregionen und funktionalen Netzwerke."
        ),
        "insights_top_networks_header": "Hauptsächlich betroffene funktionale Netzwerke",
        "insights_artifact_warning": (
            "⚠ Hinweis: {channels} sind frontale Pol-Elektroden, die durch "
            "Augenblinzeln-Artefakt beeinflusst sein können. Erhöhte Aktivität "
            "dort sollte vorsichtig interpretiert werden."
        ),
        "insights_patterns_header": "Mögliche klinische Muster",
        "insights_patterns_caption": (
            "Muster-Matches basierend auf Befund-Kombinationen. **Das sind "
            "KEINE Diagnosen** — sondern Ausgangspunkte für das Gespräch "
            "mit der Neuropädiaterin / dem Neuropädiater."
        ),
        "insights_pattern_criteria_met": "Erfüllte Kriterien ({n}/{total}):",
        "insights_pattern_questions": "Empfohlene Fragen an die Ärztin / den Arzt:",
        "insights_cross_modal_header": "Cross-modale Beobachtungen",
        "insights_cross_modal_caption": (
            "Befund-Kombinationen, die mehr aussagen als jeder Einzel-Befund."
        ),
        "insights_no_patterns": (
            "Keine klinischen Muster mit mittlerer Konfidenz erkannt. Das "
            "kann bedeuten: Befunde im Normalbereich, oder die Muster-"
            "Bibliothek deckt diese Konstellation noch nicht ab."
        ),
        "insights_patterns_locked": (
            "Der Abgleich mit klinischen Mustern (Syndrom-Namen, Fragen zu "
            "Behandlung und Therapie) ist in dieser Version zurückgehalten, "
            "bis die zugrunde liegende Messung klinisch validiert ist. Die "
            "Zahlen oben sind nur Screening-Messungen."
        ),

        "tab_clinical": "Klinik",
        "clinical_header": "Klinische Kennzahlen (v0.5)",
        "clinical_caption": (
            "Zahlen, die Ärztinnen / Ärzte gezielt sehen wollen: formaler SWI "
            "pro Schlafstadium, Wach-/Schlaf-Aktivierungsfaktor, Spike-"
            "Ausbreitungsmuster."
        ),
        "swi_header": "Spike-Wave Index (pro Schlafstadium)",
        "swi_caption": (
            "SWI = % des Stadiums mit kontinuierlicher Spike-Wave-Aktivität. "
            "CSWS / ESES-Kriterium (Tassinari): N3-SWI ≥ 85%."
        ),
        "swi_csws_met": "⚠ CSWS-Kriterium **ERFÜLLT** (N3-SWI ≥ {threshold}%)",
        "swi_csws_not_met": "CSWS-Kriterium nicht erfüllt.",
        "state_split_header": "Wach vs. Schlaf Spike-Raten",
        "state_split_caption": (
            "Getrennte Spike-Raten pro Zustand. Aktivierungsfaktor "
            "(NREM/Wach) ≥ 3 = Schlaf-Aktivierung; ≥ 10 = dramatisch."
        ),
        "synchrony_header": "Bilaterale Synchronie / Ausbreitungsmuster",
        "synchrony_caption": (
            "Wie jeder erkannte Spike sich über die Kopfhaut ausbreitet."
        ),
        "sleep_stages_header": "Schlafarchitektur",
        "sleep_stages_caption": (
            "Heuristische Stadien-Klassifikation. YASA-Modell ist auf "
            "Erwachsenen-PSG trainiert — pädiatrische Ausgabe näherungsweise."
        ),
        "staging_not_possible": (
            "Schlafstadien-Bestimmung nicht möglich: kein verwertbarer zentraler "
            "Kanal (C4/C3/Cz/Fz fehlt oder ist flach). Stadienbasierte "
            "Ergebnisse — Schlafarchitektur, Schlafaktivierung, Raten je "
            "Stadium — werden nicht berechnet."
        ),

        # v0.18.0: Advanced (Tier-2) analyses tab
        "tab_advanced": "Erweiterte Analysen",

        # Slow waves
        "sw_header": "Langsame Oszillationen (NREM-Marker)",
        "sw_caption": (
            "Langsame Wellen (0,5–2 Hz, ≥75 µV) sind ein Marker für tiefen "
            "NREM-Schlaf. Sie spiegeln kortikale Down/Up-Zyklus-Muster wider "
            "und sind mit Gedächtniskonsolidierung verknüpft. Dichte ist "
            "deskriptiv — keine Normwert-Schwellen werden angewendet."
        ),
        "sw_density": "Dichte (/min)",
        "sw_count": "Erkannte langsame Wellen",
        "sw_amplitude": "Mittlere Amplitude (µV p-p)",
        "sw_duration": "Mittlere Dauer (s)",
        "sw_slope": "Mittlere Steigung (µV/s)",
        "sw_notes_label": "Hinweise:",
        "sw_unavailable": "Langsame-Wellen-Analyse nicht verfügbar.",

        # HFO ripples
        "hfo_header": "HFO-Ripples (80–250 Hz)",
        "hfo_caption": (
            "Hochfrequente Oszillationen im Ripple-Band (80–250 Hz). "
            "Erkannt mit Staba-Energieschwellen-Methode in NREM-Epochen. "
            "HFOs auf Spikes markieren die Anfallsursprungszone bei fokalen "
            "Epilepsien. **Benötigt ≥1 kHz Abtastrate.** Nur deskriptiv."
        ),
        "hfo_unavailable": "HFO-Detektion benötigt ≥1 kHz Abtastrate ({sfreq:.0f} Hz aufgezeichnet).",
        "hfo_unavailable_generic": "HFO-Detektion für diese Aufnahme nicht verfügbar.",
        "hfo_rate_nrem": "NREM-Rate (/min)",
        "hfo_total": "Ripples gesamt",
        "hfo_isolated": "Isoliert",
        "hfo_on_spike": "Auf Spike",
        "hfo_duration": "Mittlere Dauer (ms)",
        "hfo_freq": "Mittlere Spitzenfrequenz (Hz)",
        "hfo_on_spike_pct": "Spike-Anteil: {pct:.0f}%",

        # SO–spindle coupling
        "coupling_header": "SO–Spindel-Kopplung",
        "coupling_caption": (
            "Misst, ob Schlafspindeln bevorzugt zu einer bestimmten Phase "
            "langsamer Oszillationen auftreten — ein Merkmal aktiver "
            "Gedächtniskonsolidierung. PLV (Phase-Locking-Wert) 0–1; höher = "
            "stärkere Kopplung. Rayleigh p < 0,05 zeigt nicht-uniforme "
            "Phasenverteilung. **Nur deskriptiv.**"
        ),
        "coupling_unavailable": "Kopplungsanalyse nicht verfügbar: {reason}",
        "coupling_plv": "PLV (Kopplungsstärke)",
        "coupling_phase": "Bevorzugte Phase (°)",
        "coupling_rayleigh_p": "Rayleigh-p-Wert",
        "coupling_n_spindles": "Spindeln gesamt",
        "coupling_n_so": "Langsame Oszillationen",
        "coupling_n_coupled": "Spindeln im SO-Fenster",
        "coupling_significant": "✓ Kopplung statistisch signifikant (Rayleigh p < 0,05)",
        "coupling_nonsignificant": "Keine signifikante Phasenpräferenz (Rayleigh p ≥ 0,05).",

        # IED ML
        "ied_header": "Automatisierte IED-Detektion",
        "ied_caption": (
            "Ensemble-Heuristik (Morphologie-Template + Amplitudenregel). "
            "IED-Rate (/min) und NREM-Rate (/min) sind deskriptiv. "
            "Übereinstimmung mit Morphologie-Detektor als Kreuzvalidierung. "
            "**Klinisch nicht validiert — Ergebnisse mit Neurologin/Neurologen besprechen.**"
        ),
        "ied_rate": "IED-Rate (/min)",
        "ied_count": "IED-Kandidaten",
        "ied_nrem_rate": "NREM-Rate (/min)",
        "ied_agreement": "Übereinstimmung mit Morphologie",
        "ied_rolandic": "Wahrscheinlich rolandisch-benigne",
        "ied_confidence_header": "Konfidenz-Verteilung",
        "ied_per_channel_header": "Rate nach Kanal (/min)",
        "ied_age_flag_drift": "⚠ Altersangemessenheit: Drift-Warnung — pädiatrische Regeln vorsichtig angewendet.",
        "ied_age_flag_untested": "ℹ Altersangemessenheit: Altersgruppe nicht gegen Normwerte getestet.",
        "ied_unavailable": "IED-Detektion für diese Aufnahme nicht verfügbar.",

        # v0.18.1: bipolar montage block
        "bipolar_block_header": (
            "Bipolare Montage erkannt — Analysen blockiert"
        ),
        "bipolar_block_body": (
            "Diese Datei verwendet **bipolare Ableitungen** (z.B. `{examples}`). "
            "KCNQ3-Lens-Analysen (Topographie, Morphologie, HFO, Kopplung, IED) "
            "setzen **monopolare, referenzierte** Daten voraus — Analysen auf "
            "bipolaren Kanälen liefern wissenschaftlich falsche Ergebnisse, "
            "deshalb wurden sie blockiert.\n\n"
            "**Was tun:**\n"
            "- Wenn Ihr EEG-Gerät monopolar aufgezeichnet hat, exportieren Sie "
            "die Datei mit einer gemeinsamen Referenz neu (z.B. Average, "
            "verbundene Ohren, Cz).\n"
            "- Wenn nur bipolare Daten vorliegen, kann dieses Tool sie nicht "
            "analysieren; bitte die Original-Roh-Aufnahme verwenden."
        ),
    },
}
