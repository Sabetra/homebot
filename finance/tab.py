"""Streamlit-Tab für Finanz-Analyse (Kontoauszüge).

Sub-Tabs:
    1. Import        -- PDF-Auszüge hochladen, in Finanz-DB persistieren.
    2. Konten        -- Übersicht aller bekannten Banken/Konten.
    3. Auswertungen  -- Aggregate, Kontostand, Top-Empfänger (Plotly).
    4. Buchungen     -- Filterbare Detail-Liste.

Strenger Pull-Pfad: Tab nutzt ausschliesslich ``finance.*``-Module --
keine Imports aus dem RAG-/KG-Stack, keine direkten DB-Pfade. Die einzige
Bot-seitige Abhängigkeit ist die LLM-Client-Referenz für den Extractor,
die über ``st.session_state.chat_logic.model_loader`` geholt wird (Lazy).
"""

from __future__ import annotations

import logging
import sqlite3
import tempfile
import uuid
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional

import pandas as pd
import streamlit as st
from i18n import t as i18n_t

from finance.db_schema import FinanceDB, PlanRevisionConflict
from finance.models import DEFAULT_CURRENCY
from utils.followup_question_extractor import extract_followup_questions

if TYPE_CHECKING:
    from finance.extractor import StatementImportResult

logger = logging.getLogger(__name__)


def _tr(key: str, default: str, **kwargs: Any) -> str:
    """Translate with safe fallback to the provided default text."""
    translated = i18n_t(key, **kwargs)
    if translated == key:
        if kwargs:
            try:
                return default.format(**kwargs)
            except Exception:
                return default
        return default
    return translated


# ---------------------------------------------------------------------------
# Type-safe helpers for pandas interoperability
# ---------------------------------------------------------------------------

def _safe_int(value: Any) -> int:
    """Safely extract a scalar int from a value that may be a pandas Series,
    ndarray, or plain scalar.  Raises ValueError when the value cannot be
    interpreted as an integer (SOTA: no silent fallbacks)."""
    if isinstance(value, pd.Series):
        # Series from iterrows() should have exactly one element
        scalar = value.iloc[0]
    elif hasattr(value, "item"):
        # ndarray path
        scalar = value.item()  # type: ignore[attr-defined]
    else:
        scalar = value
    return int(scalar)  # type: ignore[arg-type]


def _scalar(value: Any) -> Any:
    """Extract a plain Python scalar from a value that may be wrapped in a
    pandas container (Series / ndarray).  Used for non-numeric columns."""
    if isinstance(value, pd.Series):
        return value.iloc[0]
    if hasattr(value, "item"):
        return value.item()  # type: ignore[attr-defined]
    return value


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_llm_client():
    """Holt den LLM-Client (model_loader) aus dem Bot-Session-State."""
    chat_logic = st.session_state.get("chat_logic")
    if chat_logic is None:
        return None
    return getattr(chat_logic, "model_loader", None)


def _format_eur(value: float) -> str:
    return f"{value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _valid_month(value: str) -> bool:
    try:
        return len(value) == 7 and date.fromisoformat(f"{value}-01").strftime("%Y-%m") == value
    except ValueError:
        return False


def _format_price_change(change: Optional[dict]) -> str:
    """Formatiert eine erkannte Preisveraenderung (alt -> neu, %)."""
    if not change:
        return "—"
    pct = change.get("change_pct")
    pct_text = f" ({pct:+.1f}%)" if isinstance(pct, (int, float)) else ""
    return f"{_format_eur(float(change.get('old', 0.0)))} → {_format_eur(float(change.get('new', 0.0)))}{pct_text}"


def _relink_transfers(db: FinanceDB, *, productive_window_days: int) -> int:
    return db.relink_all_transfers(max_days=productive_window_days)


# ---------------------------------------------------------------------------
# Sub-Tab: Import
# ---------------------------------------------------------------------------


def _render_review_section(db: FinanceDB) -> None:
    """Rendert die Review-Queue: Statements, die manuelle Pruefung brauchen.

    Zeigt alle Zeilen mit ``needs_review = 1`` (fehlgeschlagener oder
    unvollstaendiger Konsistenz-Check) mit den persistierten Cents-Betraegen
    und den menschenlesbaren Gruenden. Ein Knopf loescht die Review-Marke,
    sobald der Nutzer den Auszug geprueft hat.
    """
    review = db.find_review_needed_statements()

    st.divider()
    if not review:
        st.caption(
            _tr(
                "finance_ui.review.none",
                "Keine Auszuege stehen zur Pruefung an - alle Konsistenz-Checks bestanden oder wurden als geprueft markiert.",
            )
        )
        return

    st.subheader(_tr("finance_ui.review.header", "🔎 Prüfung erforderlich"))
    st.caption(
        _tr(
            "finance_ui.review.caption",
            "{count} Auszug(e) wurden als prüfungspflichtig markiert (Konsistenz-Fehler oder unvollständige Extraktion). Prüfe die Beträge und markiere sie als geprüft, wenn alles stimmt.",
            count=len(review),
        )
    )

    for stmt in review:
        errors = (stmt.consistency_errors or "").strip()
        with st.container():
            title = "  |  ".join(
                part
                for part in [
                    stmt.source_filename or None,
                    f"{stmt.period_start or '?'} → {stmt.period_end or '?'}",
                    f"#{stmt.id}",
                ]
                if part
            )
            st.markdown(f"**{title}**")

            cols = st.columns(4)
            cols[0].metric(
                _tr("finance_ui.review.opening", "Anfangssaldo"),
                _format_eur(stmt.opening_balance_cents / 100.0) if stmt.opening_balance_cents is not None else "–",
            )
            cols[1].metric(
                _tr("finance_ui.review.closing", "Endsaldo"),
                _format_eur(stmt.closing_balance_cents / 100.0) if stmt.closing_balance_cents is not None else "–",
            )
            cols[2].metric(
                _tr("finance_ui.review.credits", "Gutschriften"),
                _format_eur(stmt.total_credits_cents / 100.0) if stmt.total_credits_cents is not None else "–",
            )
            cols[3].metric(
                _tr("finance_ui.review.debits", "Belastungen"),
                _format_eur(stmt.total_debits_cents / 100.0) if stmt.total_debits_cents is not None else "–",
            )

        if errors:
            st.error(_tr("finance_ui.review.errors", "Prüfgrund(e): {errors}", errors=errors))
        else:
            st.warning(
                _tr(
                    "finance_ui.review.no_errors",
                    "⚠️ Auszug unvollständig – keine Einzelgründe persistiert. Bitte Beträge manuell prüfen.",
                )
            )

        if st.button(
            _tr("finance_ui.review.mark_reviewed", "✅ Als geprüft markieren"),
            key=f"finance_review_mark_{stmt.id}",
        ):
            db.update_statement_consistency(stmt.id, needs_review=False)
            st.success(
                _tr(
                    "finance_ui.review.marked",
                    "✅ Auszug #{id} wurde als geprüft markiert.",
                    id=stmt.id,
                )
            )


def _render_import_tab(db: FinanceDB) -> None:
    st.subheader(_tr("finance_ui.import.subheader", "📥 Kontoauszug-Import"))
    st.caption(
        _tr(
            "finance_ui.import.caption",
            "PDF-Kontoauszug hochladen -> Docling extrahiert Text + Tabellen -> strukturierter LLM-Output befuellt die Finanz-DB. Re-Imports desselben PDFs werden idempotent erkannt (SHA-256 Hash).",
        )
    )

    _render_review_section(db)

    uploaded = st.file_uploader(
        _tr("finance_ui.import.uploader", "Kontoauszug-PDF(s) hochladen"),
        type=["pdf"],
        key="finance_pdf_upload",
        accept_multiple_files=True,
        help=(
            "Bank-Kontoauszug als PDF. Mehrere Banken werden über IBAN automatisch unterschieden. "
            "Mehrere Dateien werden im Pipeline-Modus importiert (Docling parallel zur LLM-Stage)."
        ),
    )

    if not uploaded:
        return

    if st.button(_tr("finance_ui.import.action", "🚀 Auszug(e) importieren"), type="primary", key="finance_import_btn"):
        llm_client = _get_llm_client()
        if llm_client is None:
            st.error(
                _tr(
                    "finance_ui.import.llm_missing",
                    "❌ LLM-System nicht initialisiert. Bitte zuerst in der Sidebar das AI-System laden, dann erneut importieren.",
                )
            )
            return

        # Alle Uploads auf temp-files materialisieren (Streamlit-UploadedFile
        # ist nur waehrend des Reruns lesbar).
        tmp_paths: List[str] = []
        src_names: List[Optional[str]] = []
        for u in uploaded:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(u.getbuffer())
                tmp_paths.append(tmp.name)
                src_names.append(u.name)

        from finance.extractor import FinanceExtractor

        try:
            extractor = FinanceExtractor(llm_client=llm_client, db=db)

            if len(tmp_paths) == 1:
                with st.spinner(_tr("finance_ui.import.spinner_single", "📄 Docling konvertiert PDF... 🤖 LLM extrahiert Buchungen...")):
                    results = [extractor.import_pdf(tmp_paths[0], source_filename=src_names[0])]
            else:
                progress = st.progress(0.0, text=_tr("finance_ui.import.pipeline_progress", "Pipeline-Import: {done}/{total}", done=0, total=len(tmp_paths)))

                def _on_progress(done: int, total: int) -> None:
                    progress.progress(done / total, text=_tr("finance_ui.import.pipeline_progress", "Pipeline-Import: {done}/{total}", done=done, total=total))

                with st.spinner(_tr("finance_ui.import.spinner_batch", "📄 Docling-Producer + 🤖 LLM-Consumer parallel...")):
                    results = extractor.import_pdfs_batch(
                        tmp_paths,
                        source_filenames=src_names,
                        progress_cb=_on_progress,
                    )
                progress.empty()
        finally:
            for p in tmp_paths:
                try:
                    Path(p).unlink(missing_ok=True)
                except OSError:
                    pass

        # Ergebnisse pro Datei rendern (Schleife ueber alle Imports).
        for src_name, result in zip(src_names, results):
            if len(results) > 1:
                st.markdown(_tr("finance_ui.import.file_header", "---\n### 📄 {name}", name=src_name))
            _render_import_result(result)


def _render_import_result(result: "StatementImportResult") -> None:
    """Rendert ein einzelnes StatementImportResult (UI-Zweig aus Multi-Upload)."""
    if not result.success:
        st.error(_tr("finance_ui.import.failed", "❌ Import fehlgeschlagen: {error}", error=result.error))
        if result.extracted is not None:
            with st.expander(_tr("finance_ui.import.extracted_before_error", "Extrahierte Daten (vor Persistenz-Fehler)")):
                st.json(result.extracted.model_dump())
        return

    if result.skipped_existing_pdf:
        st.info(
            _tr(
                "finance_ui.import.already_imported",
                "ℹ️ Dieses PDF wurde bereits importiert (statement_id={statement_id}). Ueberspringe - keine doppelte Buchung.",
                statement_id=result.statement_id,
            )
        )
    else:
        st.success(
            _tr(
                "finance_ui.import.success",
                "✅ Auszug importiert: {inserted} neue Buchungen, {duplicates} Duplikate verworfen.",
                inserted=result.inserted_transactions,
                duplicates=result.duplicate_transactions,
            )
        )

    if result.reconcile_new_links is not None:
        st.caption(
            _tr(
                "finance_ui.import.reconcile",
                "Post-Import-Reconcile: {count} neue Verknuepfung(en) angelegt.",
                count=result.reconcile_new_links,
            )
        )

    if result.settlement_gap_count is not None:
        status_counts = result.settlement_gap_status_counts or {}
        with st.expander(_tr("finance_ui.import.settlement_gaps", "Offene Settlement-Gaps nach Import"), expanded=False):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Kein Kandidat", int(status_counts.get("no_candidate", 0)))
            c2.metric("Außerhalb Fenster", int(status_counts.get("candidate_out_of_window", 0)))
            c3.metric("Mehrdeutig", int(status_counts.get("ambiguous_in_window", 0)))
            c4.metric("Eindeutig", int(status_counts.get("single_candidate_in_window", 0)))
            st.caption(_tr("finance_ui.import.open_statements", "Gesamt offene Statements: {count}", count=result.settlement_gap_count))

    if result.completeness_check:
        check = result.completeness_check
        sev = str(check.get("severity") or "info").lower()
        msg = str(check.get("message") or "")
        status = str(check.get("status") or "")
        if sev == "error":
            st.error(_tr("finance_ui.import.completeness", "Vollstaendigkeits-Check: {status} - {message}", status=status, message=msg))
        elif sev == "warning":
            st.warning(_tr("finance_ui.import.completeness", "Vollstaendigkeits-Check: {status} - {message}", status=status, message=msg))
        else:
            st.info(_tr("finance_ui.import.completeness", "Vollstaendigkeits-Check: {status} - {message}", status=status, message=msg))

        with st.expander(_tr("finance_ui.import.completeness_details", "Details Vollstaendigkeits-Check"), expanded=False):
            st.json(check)

    if result.consistency:
        cons = result.consistency
        c_status = str(cons.get("status") or "")
        if c_status == "failed":
            st.error(
                _tr(
                    "finance_ui.import.consistency_failed",
                    "❌ Konsistenz-Check fehlgeschlagen: {errors}",
                    errors="; ".join(cons.get("errors") or []),
                )
            )
        elif cons.get("needs_review"):
            st.warning(
                _tr(
                    "finance_ui.import.consistency_review",
                    "⚠️ Konsistenz-Check: {status} – Prüfung erforderlich.",
                    status=c_status,
                )
            )
        else:
            st.success(
                _tr(
                    "finance_ui.import.consistency_passed",
                    "✅ Konsistenz-Check bestanden (Cents-Präzision).",
                )
            )
        with st.expander(_tr("finance_ui.import.consistency_details", "Details Konsistenz-Check"), expanded=False):
            st.json(cons)

    if result.extracted is not None:
        with st.expander(_tr("finance_ui.import.extracted_details", "Extrahierte Auszugs-Details")):
            ext = result.extracted
            cols = st.columns(3)
            cols[0].metric("Bank", ext.bank.name)
            cols[1].metric("IBAN", ext.account.iban)
            cols[2].metric("Währung", ext.account.currency)
            if ext.opening_balance is not None and ext.closing_balance is not None:
                cols2 = st.columns(2)
                cols2[0].metric("Anfangssaldo", _format_eur(ext.opening_balance))
                cols2[1].metric("Endsaldo", _format_eur(ext.closing_balance))


# ---------------------------------------------------------------------------
# Sub-Tab: Konten
# ---------------------------------------------------------------------------


def _render_accounts_tab(db: FinanceDB) -> None:
    st.subheader(_tr("finance_ui.accounts.subheader", "🏦 Banken & Konten"))
    accounts = db.list_accounts()
    if not accounts:
        st.info(_tr("finance_ui.accounts.empty", "Noch keine Konten erfasst. Bitte zuerst einen Auszug importieren."))
        return

    import pandas as pd

    df = pd.DataFrame(
        [
            {
                "Bank": a.bank_name or "?",
                "IBAN": a.iban,
                "Inhaber": a.account_holder or "—",
                "Währung": a.currency,
                "Typ": a.account_type or "—",
            }
            for a in accounts
        ]
    )
    st.dataframe(df, width='stretch', hide_index=True)

    with st.expander(_tr("finance_ui.accounts.type_expander", "Konto-Typ setzen / aendern"), expanded=False):
        st.caption(
            _tr(
                "finance_ui.accounts.type_caption",
                "Der Konto-Typ steuert die Cashflow-Erkennung - z.B. erkennt das System bei `credit_card` automatisch die Sammelbelastung auf dem Girokonto als Transfer und vermeidet Doppelzaehlungen.",
            )
        )
        cols = st.columns([3, 2, 1])
        iban_options = [a.iban for a in accounts]
        sel_iban = cols[0].selectbox(_tr("finance_ui.accounts.account_label", "Konto"), iban_options, key="finance_acct_type_iban")
        selected_account = next(a for a in accounts if a.iban == sel_iban)
        type_options = ["checking", "credit_card", "savings", "cash", "investment", "other"]
        sel_type = cols[1].selectbox(
            _tr("finance_ui.accounts.type_label", "Typ"), type_options,
            index=type_options.index(selected_account.account_type) if selected_account.account_type in type_options else 0,
            key=f"finance_acct_type_kind_{selected_account.id}",
        )
        if cols[2].button(_tr("finance_ui.accounts.set_button", "Setzen"), key="finance_acct_type_set"):
            sel_acc = next((a for a in accounts if a.iban == sel_iban), None)
            if sel_acc:
                db.set_account_type(sel_acc.id, sel_type)
                st.success(_tr("finance_ui.accounts.type_set_success", "Typ fuer {iban} gesetzt: {type}", iban=sel_iban, type=sel_type))
                st.rerun()


def _render_analytics_tab(db: FinanceDB) -> None:
    st.subheader(_tr("finance_ui.analytics.subheader", "📊 Auswertungen"))
    accounts = db.list_accounts()
    if not accounts:
        st.info(_tr("finance_ui.analytics.empty", "Noch keine Daten. Bitte zuerst einen Auszug importieren."))
        return

    account_options = {f"{a.bank_name or '?'} — {a.iban}": a.id for a in accounts}
    account_options = {"(alle Konten)": None, **account_options}
    selected_label = st.selectbox(
        _tr("finance_ui.analytics.account_label", "Konto"), list(account_options.keys()), key="finance_analytics_account"
    )
    account_id: Optional[int] = account_options[selected_label]

    currencies = db.list_transaction_currencies(account_id) or [DEFAULT_CURRENCY]
    currency = st.selectbox(
        _tr("finance_ui.forecast.col_currency", "Währung"), currencies,
        key="finance_analytics_currency",
    )
    col1, col2 = st.columns(2)
    start = col1.date_input(_tr("finance_ui.analytics.date_from", "Von"), value=None, key="finance_analytics_start")
    end = col2.date_input(_tr("finance_ui.analytics.date_to", "Bis"), value=None, key="finance_analytics_end")
    start_str = start.isoformat() if isinstance(start, date) else None
    end_str = end.isoformat() if isinstance(end, date) else None
    if start_str and end_str and start_str > end_str:
        st.error(_tr("finance_ui.validation.date_range", "Das Von-Datum muss vor dem Bis-Datum liegen."))
        return

    # Monthly trend
    monthly = db.aggregate(
        group_by="month",
        account_id=account_id,
        start_date=start_str,
        end_date=end_str,
        currency=currency,
    )
    if monthly:
        import pandas as pd
        import plotly.graph_objects as go

        df_m = pd.DataFrame(
            [
                {
                    "Monat": r["key"],
                    "Einnahmen": r["income_cents"] / 100.0,
                    "Ausgaben": -r["expense_cents"] / 100.0,  # absolute für Balken
                    "Netto": r["net_cents"] / 100.0,
                }
                for r in monthly
            ]
        )
        fig = go.Figure()
        fig.add_bar(x=df_m["Monat"], y=df_m["Einnahmen"], name="Einnahmen", marker_color="#2ecc71")
        fig.add_bar(x=df_m["Monat"], y=-df_m["Ausgaben"], name="Ausgaben", marker_color="#e74c3c")
        fig.add_scatter(
            x=df_m["Monat"], y=df_m["Netto"], name="Netto", mode="lines+markers",
            line=dict(color="#34495e", width=3),
        )
        fig.update_layout(
            barmode="relative", title="Monatliche Einnahmen / Ausgaben / Netto",
            yaxis_title=currency, xaxis_title="Monat",
        )
        st.plotly_chart(fig, width='stretch')
    else:
        st.info(_tr("finance_ui.analytics.no_period_data", "Keine Buchungen im gewaehlten Zeitraum."))

    # Top counterparties
    st.markdown(_tr("finance_ui.analytics.top_counterparties", "### Top-Empfaenger / Auftraggeber"))
    top = db.aggregate(
        group_by="counterparty",
        account_id=account_id,
        start_date=start_str,
        end_date=end_str,
        currency=currency,
    )
    if top:
        import pandas as pd

        df_top = pd.DataFrame(
            [
                {
                    "Gegenseite": r["key"],
                    f"Einnahmen ({currency})": r["income_cents"] / 100.0,
                    f"Ausgaben ({currency})": r["expense_cents"] / 100.0,
                    f"Netto ({currency})": r["net_cents"] / 100.0,
                    "Anzahl": r["count"],
                }
                for r in top
            ]
        )
        df_top = df_top.reindex(
            df_top[f"Netto ({currency})"].abs().sort_values(ascending=False).index
        ).head(20)
        st.dataframe(df_top, width='stretch', hide_index=True)

    # Balance at date
    if account_id is not None and len(currencies) == 1:
        st.markdown(_tr("finance_ui.analytics.balance_on_date", "### Kontostand zum Stichtag"))
        as_of = st.date_input(_tr("finance_ui.analytics.cutoff_date", "Stichtag"), value=date.today(), key="finance_balance_date")
        balance = db.balance_at(account_id=account_id, as_of_date=as_of.isoformat())
        st.metric(_tr("finance_ui.analytics.balance_label", "Saldo am {date}", date=as_of.isoformat()), f"{_format_eur(balance['balance'])} {currency}")

    # --- Kategorien-Aufschlüsselung ---
    st.markdown(_tr("finance_ui.analytics.category_breakdown", "### Kategorien-Aufschluesselung"))
    cat_agg = db.aggregate(
        group_by="category",
        account_id=account_id,
        start_date=start_str,
        end_date=end_str,
        currency=currency,
    )
    if cat_agg:
        import pandas as pd
        import plotly.express as px

        # Trennung: nur Ausgaben (negativ) für Pie-Chart
        df_cat = pd.DataFrame(
            [
                {
                    "Kategorie": r["key"],
                    "Einnahmen": r["income_cents"] / 100.0,
                    "Ausgaben (abs)": -r["expense_cents"] / 100.0,
                    "Netto": r["net_cents"] / 100.0,
                }
                for r in cat_agg
            ]
        )
        df_exp = df_cat[df_cat["Ausgaben (abs)"] > 0].copy()
        if not df_exp.empty:
            fig_pie = px.pie(
                df_exp,
                names="Kategorie",
                values="Ausgaben (abs)",
                title="Ausgabenverteilung nach Kategorie",
                hole=0.4,
            )
            st.plotly_chart(fig_pie, width='stretch')
        st.dataframe(df_cat, width='stretch', hide_index=True)

    # --- Monats-Report mit Budget-Status ---
    st.markdown(_tr("finance_ui.analytics.monthly_report", "### Monats-Report"))
    rep_month = st.text_input(
        _tr("finance_ui.analytics.month_input", "Monat (YYYY-MM)"),
        value=date.today().strftime("%Y-%m"),
        key="finance_report_month",
    )
    report_scope = (rep_month, account_id, currency)
    if st.button(_tr("finance_ui.analytics.show_report", "Report anzeigen"), key="finance_report_btn"):
        st.session_state["finance_report_request"] = report_scope
    if st.session_state.get("finance_report_request") == report_scope:
        if not _valid_month(rep_month):
            st.error(_tr("finance_ui.validation.month", "Bitte einen gültigen Monat im Format YYYY-MM eingeben."))
            return
        rep = db.monthly_report(rep_month, account_id=account_id, currency=currency)
        cols = st.columns(4)
        cols[0].metric(_tr("finance_ui.analytics.income_metric", "Einnahmen"), _format_eur(rep["income_cents"] / 100.0))
        cols[1].metric(_tr("finance_ui.analytics.expense_metric", "Ausgaben"), _format_eur(rep["expense_cents"] / 100.0))
        cols[2].metric(_tr("finance_ui.analytics.net_metric", "Netto"), _format_eur(rep["net_cents"] / 100.0))
        cols[3].metric(_tr("finance_ui.analytics.bookings_metric", "Buchungen"), str(rep["tx_count"]))
        if rep["budget_status"]:
            import pandas as pd

            st.markdown(_tr("finance_ui.analytics.budget_status", "#### Budget-Status"))
            st.caption(_tr("finance_ui.budgets.scope", "Haushaltslimits in {currency}; Istwerte für die gewählte Kontoauswahl.", currency=DEFAULT_CURRENCY))
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Kategorie": r["category"],
                            f"Budget ({currency})": r["budget_cents"] / 100.0,
                            f"Ist ({currency})": r["actual_cents"] / 100.0,
                            f"Rest ({currency})": r["remaining_cents"] / 100.0,
                            "Buchungen": r["tx_count"],
                        }
                        for r in rep["budget_status"]
                    ]
                ),
                width='stretch',
                hide_index=True,
            )


# ---------------------------------------------------------------------------
# Forecast Plan-Items (Forecast-UX AP1, 2026-09-16)
# ---------------------------------------------------------------------------

_PLAN_STATUS_KEYS = (
    ("active", "finance_ui.forecast.plan_status_active"),
    ("paused", "finance_ui.forecast.plan_status_paused"),
    ("done", "finance_ui.forecast.plan_status_done"),
    ("rejected", "finance_ui.forecast.plan_status_rejected"),
)


def _plan_field(item: Any, name: str) -> Any:
    """PlanItem-Feld aus Dataclass ODER Dict (defensive Zugriffe, testbar)."""
    if isinstance(item, dict):
        return item.get(name)
    return getattr(item, name, None)


def _plan_status_label(status: Any) -> str:
    """i18n-Label fuer einen Plan-Item-Status (unbekannter Status: Rohwert)."""
    text = str(status or "").strip()
    for value, key in _PLAN_STATUS_KEYS:
        if value == text:
            return _tr(key, value)
    return text


def _plan_kind_label(kind: Any) -> str:
    """i18n-Label fuer die Plan-Item-Art (unbekannte Art: Rohwert)."""
    text = str(kind or "").strip()
    if text == "income":
        return _tr("finance_ui.forecast.plan_kind_income", "Einnahme")
    if text == "expense":
        return _tr("finance_ui.forecast.plan_kind_expense", "Ausgabe")
    return text


def _plan_amount_label(item: Any) -> str:
    """Cents-Feld eines Plan-Items als Betrag (None-/Fehler-sicher)."""
    try:
        return _format_eur(float(_plan_field(item, "amount_cents")) / 100.0)
    except (TypeError, ValueError):
        return "–"


def _plan_preview_parts(kind: Any, amount: Any, due_date: Any) -> Optional[tuple[str, str]]:
    """(Wirkung, Monat) fuer die Anlege-Form-Vorschau; ``None`` bei ungültig.

    Reine Funktion (testbar): Wirkung = vorzeichenbehafteter Betrag
    (Einnahme +, Ausgabe -), Monat = Fälligkeitsmonat (YYYY-MM).
    """
    try:
        value = float(amount)
    except (TypeError, ValueError):
        return None
    if value <= 0:
        return None
    month = str(due_date or "").strip()[:7]
    if len(month) != 7:
        return None
    sign = "+" if str(kind or "").strip() == "income" else "-"
    return f"{sign}{_format_eur(value)}", month


def _plan_item_rows(items: Any) -> list[dict[str, Any]]:
    """Tabellenzeilen fuer bestehende Plan-Items (reine Funktion, testbar)."""
    rows: list[dict[str, Any]] = []
    for item in items or []:
        if item is None:
            continue
        kind = str(_plan_field(item, "kind") or "").strip()
        if kind not in ("income", "expense"):
            continue
        try:
            amount = float(_plan_field(item, "amount_cents")) / 100.0
        except (TypeError, ValueError):
            continue
        if amount <= 0:
            continue
        rows.append(
            {
                _tr("finance_ui.forecast.plan_col_title", "Titel"): str(_plan_field(item, "title") or ""),
                _tr("finance_ui.forecast.plan_col_kind", "Art"): _plan_kind_label(kind),
                _tr("finance_ui.forecast.plan_col_amount", "Betrag"): _format_eur(amount),
                _tr("finance_ui.forecast.plan_col_due", "Fällig"): str(_plan_field(item, "due_date") or ""),
                _tr("finance_ui.forecast.plan_col_note", "Notiz"): str(_plan_field(item, "notes") or ""),
                _tr("finance_ui.forecast.plan_col_status", "Status"): _plan_status_label(_plan_field(item, "status")),
                _tr("finance_ui.forecast.plan_col_revision", "Rev."): str(_plan_field(item, "revision") or ""),
            }
        )
    return rows


def _plan_flash(message: str) -> None:
    """Flash-Nachricht ueber ``st.rerun()`` hinweg anzeigen (Session-State)."""
    st.session_state["finance_forecast_plan_flash"] = message


def _render_forecast_tab(db: FinanceDB) -> None:
    """Rendert den Prognosen-Sub-Tab (Phase 1 'Monarch-Core').

    Schedule-first-Hybrid: deterministische wiederkehrende Zahlungen +
    saisonale Residual-Prognose (Bootstrap-KI) + Guthaben-Projektion.
    Alles lokal und deterministisch (FinanceTools, kein LLM).
    """
    st.subheader(_tr("finance_ui.forecast.subheader", "📈 Prognosen"))
    accounts = db.list_accounts()
    if not accounts:
        st.info(_tr("finance_ui.forecast.empty", "Noch keine Daten. Bitte zuerst einen Auszug importieren."))
        return

    from finance.tools import FinanceTools

    tools = FinanceTools(db)
    all_accounts_label = _tr("finance_ui.forecast.all_accounts", "Alle Konten")
    account_labels = [all_accounts_label] + [a.iban for a in accounts]
    sel_label = st.selectbox(
        _tr("finance_ui.forecast.account_label", "Konto"),
        account_labels,
        key="finance_forecast_account",
    )
    iban_filter = {"iban": sel_label} if sel_label != all_accounts_label else {}

    col_a, col_b, col_c, col_d = st.columns(4)
    forecast_months = int(col_a.slider(_tr("finance_ui.forecast.horizon", "Prognose-Horizont (Monate)"), 1, 24, 6, key="finance_forecast_horizon"))
    lookback_months = int(col_b.slider(_tr("finance_ui.forecast.lookback", "Rückblick (Monate)"), 3, 36, 12, key="finance_forecast_lookback"))
    confidence = float(col_c.slider(_tr("finance_ui.forecast.confidence", "Konfidenz"), 0.50, 0.99, 0.80, 0.01, key="finance_forecast_confidence"))
    include_balance = bool(col_d.checkbox(_tr("finance_ui.forecast.include_balance", "Guthaben-Prognose"), value=True, key="finance_forecast_balance"))

    include_manual_plan = bool(st.checkbox(
        _tr("finance_ui.forecast.plan_include", "Mit geplanten Ein-/Auszahlungen rechnen"),
        value=False, key="finance_forecast_plan_include",
    ))
    manual_start_balance: Optional[float] = None
    if include_manual_plan:
        raw_start = st.number_input(
            _tr("finance_ui.forecast.plan_start_balance", "Startsaldo (optional, ersetzt den Ist-Stand)"),
            value=float("nan"), format="%.2f", key="finance_forecast_plan_start",
        )
        if raw_start == raw_start:  # NaN-Check: leer = Ist-Stand bleibt Basis
            manual_start_balance = float(raw_start)

    forecast_params: dict = {
        "forecast_months": forecast_months,
        "lookback_months": lookback_months,
        "confidence_level": confidence,
        "include_balance": include_balance,
        **iban_filter,
    }
    if include_manual_plan:
        forecast_params["include_manual_plan"] = True
    if manual_start_balance is not None:
        forecast_params["manual_start_balance"] = manual_start_balance

    forecast = tools.cash_flow_forecast(forecast_params)
    if not forecast.get("success"):
        st.error(_tr("finance_ui.forecast.error", "Prognose fehlgeschlagen: {error}", error=str(forecast.get("error") or "?")))
        return

    for note in forecast.get("notes") or []:
        st.caption(note)

    import plotly.graph_objects as go

    balance_info = forecast.get("balance")
    for result in forecast.get("results") or []:
        currency = result.get("currency", "?")
        months = result.get("months") or []
        st.markdown(_tr("finance_ui.forecast.month_table", "#### Monats-Prognose ({currency})", currency=currency))
        if not months:
            st.caption(_tr("finance_ui.forecast.no_forecast", "Keine Währungsreihen für die Prognose verfügbar."))
            continue
        has_plan = include_manual_plan and any("net_with_plan" in m for m in months)
        rows: list[dict[str, Any]] = []
        for m in months:
            row: dict[str, Any] = {
                _tr("finance_ui.forecast.col_month", "Monat"): m["month"],
                _tr("finance_ui.forecast.col_income", "Einnahmen"): _format_eur(m.get("income", 0.0)),
                _tr("finance_ui.forecast.col_recurring", "Wiederkehrend"): _format_eur(m.get("recurring", 0.0)),
                _tr("finance_ui.forecast.col_variable", "Variable Ausgaben"): _format_eur(m.get("variable", 0.0)),
                _tr("finance_ui.forecast.col_net", "Netto"): _format_eur(m.get("net", 0.0)),
            }
            if "balance" in m:
                row[_tr("finance_ui.forecast.col_balance", "Guthaben")] = _format_eur(m["balance"])
            if has_plan and "net_with_plan" in m:
                row[_tr("finance_ui.forecast.col_net_with_plan", "Netto (mit Plan)")] = _format_eur(m["net_with_plan"])
            if has_plan and "balance_with_plan" in m:
                row[_tr("finance_ui.forecast.col_balance_with_plan", "Guthaben (mit Plan)")] = _format_eur(m["balance_with_plan"])
            rows.append(row)
        df = pd.DataFrame(rows)
        st.dataframe(df, width='stretch', hide_index=True)

        if balance_info is not None and all("balance" in m for m in months):
            x = [m["month"] for m in months]
            balance_series = [m["balance"] for m in months]
            low_series = [m.get("balance_low", m["balance"]) for m in months]
            high_series = [m.get("balance_high", m["balance"]) for m in months]
            start_balance = balance_info.get("start_balance")
            if start_balance is not None:
                # Startpunkt = Referenzdatum, nicht der erste Prognose-Monat.
                start_label = forecast.get("reference_date") or x[0]
                x = [start_label] + x
                balance_series = [start_balance] + balance_series
                low_series = [start_balance] + low_series
                high_series = [start_balance] + high_series
            fig = go.Figure()
            fig.add_scatter(x=x, y=low_series, line=dict(width=0), hoverinfo="skip", showlegend=False)
            fig.add_scatter(
                x=x,
                y=high_series,
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(52, 152, 219, 0.25)",
                name=_tr("finance_ui.forecast.band", "Konfidenzband"),
            )
            fig.add_scatter(
                x=x,
                y=balance_series,
                mode="lines+markers",
                line=dict(color="#2c3e50", width=3),
                name=_tr("finance_ui.forecast.balance", "Guthaben"),
            )
            if include_manual_plan and start_balance is not None and all("balance_with_plan" in m for m in months):
                fig.add_scatter(
                    x=x,
                    y=[start_balance] + [m["balance_with_plan"] for m in months],
                    mode="lines+markers",
                    line=dict(color="#27ae60", width=2, dash="dot"),
                    name=_tr("finance_ui.forecast.col_balance_with_plan", "Guthaben (mit Plan)"),
                )
            fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", yanchor="bottom", y=1.02))
            fig.add_hline(y=0, line=dict(color="red", width=1, dash="dot"))
            st.plotly_chart(fig, width='stretch')

    rest_month = forecast.get("rest_month")
    if isinstance(rest_month, dict):
        st.markdown(
            _tr(
                "finance_ui.forecast.rest_month_title",
                "#### Restmonat ({reference})",
                reference=forecast.get("reference_date", ""),
            )
        )
        rest_parts = [
            f"{_tr('finance_ui.forecast.col_due', 'Fällig')}: {rest_month.get('period_start', '')} – {rest_month.get('period_end', '')}",
            f"{_tr('finance_ui.forecast.rest_days', 'Verbleibende Tage')}: {rest_month.get('days_remaining', '')}",
        ]
        if "manual_plan" in rest_month:
            rest_parts.append(f"{_tr('finance_ui.forecast.plan_title', 'Geplante Ein-/Auszahlungen')}: {_format_eur(rest_month['manual_plan'])}")
        if "net_with_plan" in rest_month:
            rest_parts.append(f"{_tr('finance_ui.forecast.col_net', 'Netto')}: {_format_eur(rest_month['net_with_plan'])}")
        if "balance_with_plan" in rest_month:
            rest_parts.append(f"{_tr('finance_ui.forecast.col_balance_with_plan', 'Guthaben (mit Plan)')}: {_format_eur(rest_month['balance_with_plan'])}")
        st.caption("  |  ".join(rest_parts))

    _render_forecast_bills(tools, iban_filter)
    _render_forecast_audit(tools, iban_filter)
    _render_forecast_plan_section(db, iban_filter)
    _render_forecast_series_section(tools, iban_filter)


def _render_forecast_plan_section(db: FinanceDB, iban_filter: dict) -> None:
    """Geplante Ein-/Auszahlungen (Forecast-UX AP1).

    Anlegen (mit Vorschau), Listen, Status setzen, Löschen (mit
    Bestätigung) und einstufiges Rückgängig. Plan-Items sind Annahmen,
    nie Buchungseinträge (kein Guthaben-Effekt).
    """
    st.markdown(_tr("finance_ui.forecast.plan_title", "### Geplante Ein-/Auszahlungen"))
    accounts = db.list_accounts()
    if not accounts:
        st.info(_tr("finance_ui.goals.need_accounts", "Kein Konto vorhanden. Bitte zuerst einen Auszug importieren."))
        return
    _render_forecast_plan_create(db, accounts, iban_filter)
    _render_forecast_plan_list(db, iban_filter)


def _render_forecast_plan_create(db: FinanceDB, accounts: list, iban_filter: dict) -> None:
    """Anlege-Form fuer Plan-Items (Vorschau, Speichern, Verwerfen)."""
    st.markdown(_tr("finance_ui.forecast.plan_add", "#### Neues Plan-Item"))
    iban_options = [a.iban for a in accounts]
    default_iban = (iban_filter or {}).get("iban")
    default_index = iban_options.index(default_iban) if default_iban in iban_options else 0
    with st.form("finance_forecast_plan_create", clear_on_submit=True):
        kind = st.radio(
            _tr("finance_ui.forecast.plan_kind", "Art"),
            ["income", "expense"],
            format_func=_plan_kind_label,
            horizontal=True,
            key="finance_forecast_plan_kind",
        )
        amount = st.number_input(
            _tr("finance_ui.forecast.plan_amount", "Betrag"),
            min_value=0.0, step=100.0, format="%.2f",
            key="finance_forecast_plan_amount",
        )
        due_date = st.date_input(
            _tr("finance_ui.forecast.plan_due", "Fällig am"),
            value=date.today(),
            key="finance_forecast_plan_due",
        )
        iban = st.selectbox(
            _tr("finance_ui.forecast.account_label", "Konto"),
            iban_options,
            index=default_index,
            key="finance_forecast_plan_iban",
        )
        note = st.text_input(
            _tr("finance_ui.forecast.plan_note", "Notiz (optional)"),
            key="finance_forecast_plan_note",
        )
        preview = _plan_preview_parts(kind, amount, due_date)
        if preview is not None:
            effect, month = preview
            st.caption(
                _tr("finance_ui.forecast.plan_preview", "Vorschau: {effect} im Monat {month}", effect=effect, month=month)
            )
        save_col, discard_col = st.columns(2)
        submitted = save_col.form_submit_button(_tr("finance_ui.forecast.plan_save", "Speichern"))
        discard_col.form_submit_button(_tr("finance_ui.forecast.plan_discard", "Verwerfen"))
    if not submitted:
        # "Verwerfen" = Form wird geleert (clear_on_submit), sonst nichts tun.
        return
    try:
        amount_value = float(amount)
    except (TypeError, ValueError):
        st.error(_tr("finance_ui.forecast.plan_amount_required", "Der Betrag muss positiv sein."))
        return
    if amount_value <= 0:
        st.error(_tr("finance_ui.forecast.plan_amount_required", "Der Betrag muss positiv sein."))
        return
    due_iso = due_date.isoformat() if hasattr(due_date, "isoformat") else str(due_date or "").strip()
    if not due_iso:
        st.error(_tr("finance_ui.forecast.plan_due_required", "Fälligkeitsdatum fehlt."))
        return
    try:
        db.create_plan_item(
            iban=iban,
            kind=kind,
            amount_cents=int(round(amount_value * 100)),
            due_date=due_iso,
            currency=next((a.currency for a in accounts if a.iban == iban), DEFAULT_CURRENCY),
            notes=str(note or "").strip() or None,
            client_token=uuid.uuid4().hex,
        )
    except (ValueError, sqlite3.Error) as exc:
        st.error(_tr("finance_ui.forecast.plan_save_error", "Speichern fehlgeschlagen: {error}", error=str(exc)))
        return
    _plan_flash(_tr("finance_ui.forecast.plan_saved", "Plan-Item gespeichert."))
    st.rerun()


def _render_forecast_plan_list(db: FinanceDB, iban_filter: dict) -> None:
    """Bestehende Plan-Items: Status, Loeschen (mit Bestätigung), Rueckgaengig."""
    flash = st.session_state.pop("finance_forecast_plan_flash", None)
    if flash:
        st.success(flash)
    iban = (iban_filter or {}).get("iban")
    try:
        items = db.list_plan_items(iban=iban) if iban else db.list_plan_items()
    except sqlite3.Error as exc:
        st.error(_tr("finance_ui.forecast.plan_error", "Fehler: {error}", error=str(exc)))
        return
    if not items:
        st.info(_tr("finance_ui.forecast.plan_empty", "Noch keine geplanten Ein-/Auszahlungen."))
        return
    st.markdown(_tr("finance_ui.forecast.plan_list", "#### Bestehende Plan-Items"))
    rows = _plan_item_rows(items)
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    status_labels = {value: _tr(key, value) for value, key in _PLAN_STATUS_KEYS}
    for item in items:
        if item is None:
            continue
        item_id = _plan_field(item, "id")
        if item_id is None:
            continue
        title = str(_plan_field(item, "title") or "") or f"#{item_id}"
        with st.expander(f"{title} ({_plan_status_label(_plan_field(item, 'status'))})"):
            caption_parts = [
                str(_plan_field(item, "due_date") or ""),
                _plan_kind_label(_plan_field(item, "kind")),
                _plan_amount_label(item),
                str(_plan_field(item, "currency") or ""),
                f"{_tr('finance_ui.forecast.plan_col_revision', 'Rev.')} {_plan_field(item, 'revision') or ''}",
            ]
            st.caption("  |  ".join(part for part in caption_parts if part))
            note_text = str(_plan_field(item, "notes") or "").strip()
            if note_text:
                st.caption(note_text)
            cols = st.columns(6)
            expected_revision = _plan_field(item, "revision")
            for col, status in zip(cols[:4], ("active", "paused", "done", "rejected")):
                if col.button(status_labels[status], key=f"finance_forecast_plan_status_{item_id}_{status}"):
                    try:
                        db.set_plan_item_status(item_id, status, expected_revision=expected_revision)
                    except PlanRevisionConflict:
                        st.error(_tr("finance_ui.forecast.plan_error", "Fehler: {error}", error="Revision-Konflikt. Bitte aktualisieren."))
                        return
                    except sqlite3.Error as exc:
                        st.error(_tr("finance_ui.forecast.plan_error", "Fehler: {error}", error=str(exc)))
                        return
                    _plan_flash(_tr("finance_ui.forecast.plan_status_changed", "Status auf {status} gesetzt.", status=status_labels[status]))
                    st.rerun()
            if cols[4].button(_tr("finance_ui.forecast.plan_delete", "Löschen"), key=f"finance_forecast_plan_delete_{item_id}"):
                if st.checkbox(_tr("finance_ui.forecast.plan_delete_confirm", "Löschen bestätigen"), key=f"finance_forecast_plan_delete_confirm_{item_id}"):
                    try:
                        db.delete_plan_item(item_id)
                    except sqlite3.Error as exc:
                        st.error(_tr("finance_ui.forecast.plan_error", "Fehler: {error}", error=str(exc)))
                        return
                    _plan_flash(_tr("finance_ui.forecast.plan_deleted", "Plan-Item gelöscht (mit „Rückgängig“ wiederherstellbar)."))
                    st.rerun()
            if cols[5].button(_tr("finance_ui.forecast.plan_undo", "Rückgängig"), key=f"finance_forecast_plan_undo_{item_id}"):
                try:
                    db.undo_plan_change(item_id)
                except (ValueError, sqlite3.Error) as exc:
                    st.error(_tr("finance_ui.forecast.plan_error", "Fehler: {error}", error=str(exc)))
                    return
                _plan_flash(_tr("finance_ui.forecast.plan_undone", "Letzte Änderung rückgängig gemacht."))
                st.rerun()


# ---------------------------------------------------------------------------
# Forecast Serien & Kandidaten (Forecast-UX AP2 Stage 3, 2026-09-18)
# ---------------------------------------------------------------------------

_SERIES_STATUS_KEYS = (
    ("active", "finance_ui.forecast.series_status_active"),
    ("paused", "finance_ui.forecast.series_status_paused"),
    ("ended", "finance_ui.forecast.series_status_ended"),
)


def _series_flash(message: str) -> None:
    """Flash-Nachricht ueber ``st.rerun()`` hinweg anzeigen (Session-State)."""
    st.session_state["finance_forecast_series_flash"] = message


def _series_cadence_label(cadence: Any, period_n: Any) -> str:
    """i18n-Label fuer den Serien-Turnus (unbekannt: Rohwert; reine Funktion)."""
    text = str(cadence or "").strip()
    if text == "monthly":
        return _tr("finance_ui.forecast.series_cadence_monthly", "Monatlich")
    if text == "weekly":
        return _tr("finance_ui.forecast.series_cadence_weekly", "Wöchentlich")
    if text == "yearly":
        return _tr("finance_ui.forecast.series_cadence_yearly", "Jährlich")
    try:
        n = int(period_n)
    except (TypeError, ValueError):
        n = 1
    if text == "n_months":
        if n <= 1:
            return _tr("finance_ui.forecast.series_cadence_monthly", "Monatlich")
        return _tr("finance_ui.forecast.series_cadence_n_months", "Alle {n} Monate", n=n)
    if text == "n_weeks":
        if n <= 1:
            return _tr("finance_ui.forecast.series_cadence_weekly", "Wöchentlich")
        return _tr("finance_ui.forecast.series_cadence_n_weeks", "Alle {n} Wochen", n=n)
    return text


def _series_status_label(status: Any) -> str:
    """i18n-Label fuer den Serien-Status (unbekannt: Rohwert)."""
    text = str(status or "").strip()
    for value, key in _SERIES_STATUS_KEYS:
        if value == text:
            return _tr(key, value)
    return text


def _series_source_label(source: Any) -> str:
    """i18n-Label fuer die Serien-Herkunft (unbekannt: Rohwert)."""
    text = str(source or "").strip()
    if text == "manual":
        return _tr("finance_ui.forecast.series_source_manual", "manuell")
    if text == "detected":
        return _tr("finance_ui.forecast.series_source_detected", "erkannt")
    return text


def _series_amount_label(item: Any) -> str:
    """Serien-Betrag (Tool-Dict, Dezimal) formatiert; None-/Fehler-sicher."""
    try:
        return _format_eur(float(_plan_field(item, "amount")))
    except (TypeError, ValueError):
        return "–"


def _render_forecast_series_section(tools: Any, iban_filter: dict) -> None:
    """Wiederkehrende Serien + Erkennungs-Kandidaten (AP2 S3).

    Kandidaten sind Vorschlaege (pending) — Bestaetigung/Abweisung ist immer
    eine explizite Nutzerentscheidung. Statusaktionen laufen ueber die
    kanonischen Finance-Tools (keine direkten DAO-Schreibzugriffe, kein LLM).
    """
    flash = st.session_state.pop("finance_forecast_series_flash", None)
    if flash:
        st.success(flash)
    st.markdown(_tr("finance_ui.forecast.series_title", "### Wiederkehrende Serien & Vorschläge"))
    _render_forecast_series_candidates(tools, iban_filter)
    st.divider()
    _render_forecast_series_list(tools, iban_filter)


def _render_forecast_series_candidates(tools: Any, iban_filter: dict) -> None:
    """Kandidaten: erkennen (deterministisch), listen, bestaetigen, ablehnen."""
    st.markdown(_tr("finance_ui.forecast.series_cand_title", "#### Erkennungs-Kandidaten"))
    if st.button(_tr("finance_ui.forecast.series_detect", "Wiederkehrende Muster erkennen"), key="finance_forecast_series_detect"):
        result = tools.detect_series_candidates(dict(iban_filter or {}))
        if result.get("success"):
            _series_flash(
                _tr(
                    "finance_ui.forecast.series_detected",
                    "{count} Kandidat(en) gefunden ({new} neu).",
                    count=result.get("count", 0),
                    new=result.get("new_candidates", 0),
                )
            )
            st.rerun()
        st.error(_tr("finance_ui.forecast.series_error", "Fehler: {error}", error=str(result.get("error") or "?")))
        return
    res = tools.list_series_candidates(dict(iban_filter or {}))
    if not res.get("success"):
        st.error(_tr("finance_ui.forecast.series_error", "Fehler: {error}", error=str(res.get("error") or "?")))
        return
    pending = [c for c in res.get("candidates") or [] if isinstance(c, dict) and c.get("status") == "pending"]
    if not pending:
        st.info(_tr("finance_ui.forecast.series_cand_empty", "Keine ausstehenden Vorschläge."))
        return
    for idx, cand in enumerate(pending):
        fingerprint = str(cand.get("fingerprint") or "").strip()
        if not fingerprint:
            continue
        counterparty = str(cand.get("counterparty") or "—").strip()
        cadence_text = _series_cadence_label(cand.get("cadence"), cand.get("period_n"))
        amount_text = _series_amount_label(cand)
        currency = str(cand.get("currency") or "")
        kind_text = _plan_kind_label(cand.get("direction"))
        confidence = cand.get("confidence")
        conf_text = (
            f" · {_tr('finance_ui.forecast.series_confidence', 'Konfidenz')} {confidence:.2f}"
            if isinstance(confidence, (int, float)) and not isinstance(confidence, bool)
            else ""
        )
        with st.expander(f"{counterparty} · {cadence_text} · {amount_text} {currency} {kind_text}{conf_text}"):
            evidence = [e for e in (cand.get("evidence") or []) if isinstance(e, dict)]
            if evidence:
                st.caption(_tr("finance_ui.forecast.series_cand_evidence", "Beobachtungen"))
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                _tr("finance_ui.forecast.col_due", "Fällig"): str(e.get("date") or ""),
                                _tr("finance_ui.forecast.col_amount", "Betrag"): _format_eur(float(e.get("amount") or 0.0)),
                            }
                            for e in evidence
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.caption(_tr("finance_ui.forecast.series_cand_no_evidence", "Keine Beobachtungen."))
            col_confirm, col_reject = st.columns(2)
            if col_confirm.button(_tr("finance_ui.forecast.series_cand_confirm", "Bestätigen"), key=f"finance_forecast_series_cand_confirm_{idx}"):
                confirm_res = tools.confirm_candidate({"fingerprint": fingerprint})
                if confirm_res.get("success"):
                    _series_flash(_tr("finance_ui.forecast.series_cand_confirmed", "Kandidat als Serie bestätigt."))
                    st.rerun()
                st.error(_tr("finance_ui.forecast.series_error", "Fehler: {error}", error=str(confirm_res.get("error") or "?")))
            if col_reject.button(_tr("finance_ui.forecast.series_cand_reject", "Ablehnen"), key=f"finance_forecast_series_cand_reject_{idx}"):
                reject_res = tools.reject_candidate({"fingerprint": fingerprint})
                if reject_res.get("success"):
                    _series_flash(_tr("finance_ui.forecast.series_cand_rejected", "Kandidat abgelehnt."))
                    st.rerun()
                st.error(_tr("finance_ui.forecast.series_error", "Fehler: {error}", error=str(reject_res.get("error") or "?")))


def _series_status_action(tools: Any, tool_name: str, series_id: Any) -> None:
    """Gemeinsame Logik fuer Pausieren/Fortsetzen/Beenden (kanonische Tools)."""
    new_status = {"pause_series": "paused", "resume_series": "active", "end_series": "ended"}[tool_name]
    result = getattr(tools, tool_name)({"series_id": series_id})
    if result.get("success"):
        _series_flash(_tr("finance_ui.forecast.series_status_changed", "Status auf {status} gesetzt.", status=_series_status_label(new_status)))
        st.rerun()
    st.error(_tr("finance_ui.forecast.series_error", "Fehler: {error}", error=str(result.get("error") or "?")))


def _render_forecast_series_list(tools: Any, iban_filter: dict) -> None:
    """Bestaetigte Serien: Uebersicht + Statusaktionen (pause/resume/end)."""
    st.markdown(_tr("finance_ui.forecast.series_list_title", "#### Bestätigte Serien"))
    res = tools.list_series(dict(iban_filter or {}))
    if not res.get("success"):
        st.error(_tr("finance_ui.forecast.series_error", "Fehler: {error}", error=str(res.get("error") or "?")))
        return
    series = [s for s in res.get("series") or [] if isinstance(s, dict)]
    if not series:
        st.info(_tr("finance_ui.forecast.series_empty", "Noch keine wiederkehrenden Serien."))
        return
    rows = [
        {
            "ID": s.get("id"),
            _tr("finance_ui.forecast.col_counterparty", "Gegenseite"): str(s.get("counterparty") or "—"),
            _tr("finance_ui.forecast.series_col_cadence", "Turnus"): _series_cadence_label(s.get("cadence"), s.get("period_n")),
            _tr("finance_ui.forecast.col_amount", "Betrag"): _series_amount_label(s),
            _tr("finance_ui.forecast.col_currency", "Währung"): str(s.get("currency") or ""),
            _tr("finance_ui.forecast.series_col_direction", "Art"): _plan_kind_label(s.get("direction")),
            _tr("finance_ui.forecast.series_col_status", "Status"): _series_status_label(s.get("status")),
            _tr("finance_ui.forecast.series_col_source", "Quelle"): _series_source_label(s.get("source")),
        }
        for s in series
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    for s in series:
        series_id = s.get("id")
        if series_id is None:
            continue
        status = str(s.get("status") or "")
        counterparty = str(s.get("counterparty") or f"#{series_id}").strip()
        cadence_text = _series_cadence_label(s.get("cadence"), s.get("period_n"))
        amount_text = _series_amount_label(s)
        currency = str(s.get("currency") or "")
        with st.expander(f"{counterparty} · {cadence_text} · {amount_text} {currency} · {_series_status_label(status)}"):
            effective_from = str(s.get("effective_from") or "").strip()
            effective_to = str(s.get("effective_to") or "").strip()
            if effective_from or effective_to:
                st.caption(
                    _tr(
                        "finance_ui.forecast.series_window",
                        "Gültig {from_date} – {to_date}",
                        from_date=effective_from or "…",
                        to_date=effective_to or "…",
                    )
                )
            if status == "active":
                cols = st.columns(2)
                if cols[0].button(_tr("finance_ui.forecast.series_pause", "Pausieren"), key=f"finance_forecast_series_pause_{series_id}"):
                    _series_status_action(tools, "pause_series", series_id)
                if cols[1].button(_tr("finance_ui.forecast.series_end", "Beenden"), key=f"finance_forecast_series_end_{series_id}"):
                    _series_status_action(tools, "end_series", series_id)
            elif status == "paused":
                cols = st.columns(2)
                if cols[0].button(_tr("finance_ui.forecast.series_resume", "Fortsetzen"), key=f"finance_forecast_series_resume_{series_id}"):
                    _series_status_action(tools, "resume_series", series_id)
                if cols[1].button(_tr("finance_ui.forecast.series_end", "Beenden"), key=f"finance_forecast_series_end_{series_id}"):
                    _series_status_action(tools, "end_series", series_id)
            elif status == "ended":
                st.caption(_tr("finance_ui.forecast.series_ended_hint", "Beendet — keine Vorkommen mehr im Kalender."))


def _forecast_cadence_label(cadence: Any, period_n: Any) -> str:
    """AP3: Turnus-Label fuer geschätzte/bestatigte Cadences (i18n)."""
    return _series_cadence_label(cadence, period_n)


def _forecast_source_label(source: Any) -> str:
    """AP3: cadence_source -> UI-Label (bestaetigt/geschätzt)."""
    key = {
        "series": "finance_ui.forecast.bills_source_series",
        "estimated": "finance_ui.forecast.bills_source_estimated",
    }.get(str(source or ""), None)
    if key is None:
        return ""
    return _tr(key, "geschätzt" if source == "estimated" else "bestätigt")


def _suppress_action(tools: Any, iban: Any, counterparty: Any) -> None:
    """AP3: Prognose-Unterdrueckung anwenden (reversibel, Write-Tool)."""
    result = tools.suppress_forecast({"iban": iban, "counterparty": counterparty})
    if result.get("success"):
        _series_flash(
            _tr("finance_ui.forecast.suppress_ok", "„{name}” aus der Prognose entfernt (reversibel).", name=counterparty)
        )
        st.rerun()
    st.error(_tr("finance_ui.forecast.series_error", "Fehler: {error}", error=str(result.get("error") or "?")))


def _restore_action(tools: Any, iban: Any, counterparty: Any) -> None:
    """AP3: Prognose-Unterdrueckung aufheben (reversibel, Write-Tool)."""
    result = tools.restore_forecast({"iban": iban, "counterparty": counterparty})
    if result.get("success"):
        _series_flash(
            _tr("finance_ui.forecast.restore_ok", "„{name}” wieder in der Prognose.", name=counterparty)
        )
        st.rerun()
    st.error(_tr("finance_ui.forecast.series_error", "Fehler: {error}", error=str(result.get("error") or "?")))


def _render_forecast_suppressed(tools: Any, iban_filter: dict) -> None:
    """AP3: Aktive Prognose-Unterdrückungen mit Restore-Buttons."""
    res = tools.list_forecast_suppressions(dict(iban_filter or {}))
    if not res.get("success"):
        return
    rows = [r for r in res.get("suppressions") or [] if isinstance(r, dict)]
    if not rows:
        return
    st.markdown(_tr("finance_ui.forecast.suppressed_title", "#### Aus der Prognose entfernt (reversibel)"))
    # Deduplizierung (Fix 2026-10-02, vgl. docs/03_FINANCE_MODULE.md 23.6):
    # Gleicher Key-Muster wie o. A. (iban, cp) ohne Waehrung. Pro (iban, cp)
    # ein Restore-Button, um StreamlitDuplicateElementKey zu vermeiden.
    seen_restore_keys: set = set()
    for r in rows:
        cp = str(r.get("counterparty") or "").strip()
        iban = r.get("iban")
        dedup_key = (str(iban), cp)
        if dedup_key in seen_restore_keys:
            continue
        seen_restore_keys.add(dedup_key)
        reason = str(r.get("reason") or "").strip()
        label = cp or "—"
        if reason:
            label += f" · {reason}"
        col_r, btn = st.columns([4, 1])
        col_r.caption(label)
        if btn.button(
            _tr("finance_ui.forecast.restore_btn", "↩️ Wiederherstellen"),
            key=f"finance_forecast_restore_{abs(hash((str(iban), cp)))}",
        ):
            _restore_action(tools, iban, cp)


def _render_forecast_bills(tools: Any, iban_filter: dict) -> None:
    """Kommende Faelligkeiten: Projektion der wiederkehrenden Fälligkeiten."""
    st.markdown(_tr("finance_ui.forecast.bills_title", "### Kommende Fälligkeiten"))
    window_days = int(st.slider(_tr("finance_ui.forecast.bills_window", "Fenster (Tage)"), 7, 180, 30, 7, key="finance_forecast_bills_window"))
    bills = tools.upcoming_bills({"days_ahead": window_days, **iban_filter})
    if not bills.get("success"):
        st.error(_tr("finance_ui.forecast.series_error", "Fehler: {error}", error=str(bills.get("error") or "?")))
        return
    if not bills.get("count"):
        _render_forecast_suppressed(tools, iban_filter)
        st.info(_tr("finance_ui.forecast.bills_empty", "Keine wiederkehrenden Zahlungen im gewählten Fenster."))
        return
    df = pd.DataFrame(
        [
            {
                _tr("finance_ui.forecast.col_counterparty", "Gegenseite"): b["counterparty"],
                _tr("finance_ui.forecast.col_due", "Fällig am"): b["next_due"],
                _tr("finance_ui.forecast.col_days", "Tage"): b["days_until"],
                _tr("finance_ui.forecast.col_amount", "Betrag"): _format_eur(b["amount"]),
                _tr("finance_ui.forecast.col_currency", "Währung"): b["currency"],
                _tr("finance_ui.forecast.col_category", "Kategorie"): b.get("category") or "—",
                _tr("finance_ui.forecast.bills_col_cadence", "Turnus"): _forecast_cadence_label(b.get("estimated_cadence"), b.get("estimated_period_n")) if b.get("estimated_cadence") else "—",
                _tr("finance_ui.forecast.bills_col_annual_est", "Jährlich (est.)"): _format_eur(b.get("estimated_annual")) if b.get("estimated_annual") is not None else "—",
                _tr("finance_ui.forecast.bills_col_source", "Quelle"): _forecast_source_label(b.get("cadence_source")),
                _tr("finance_ui.forecast.col_subscription", "Abo?"): "✅" if b.get("subscription_like") else "",
            }
            for b in bills["bills"]
        ]
    )
    st.dataframe(df, width='stretch', hide_index=True)
    if bills.get("total_in_window") is not None:
        st.metric(_tr("finance_ui.forecast.bills_total", "Summe im Fenster"), _format_eur(bills["total_in_window"]))
    # AP3: je Zeile reversible Prognose-Unterdrueckung (Write-Tool).
    # Deduplizierung (Fix 2026-10-02, vgl. docs/03_FINANCE_MODULE.md 23.6):
    # Die Streamlit-Key basiert auf (iban, counterparty) OHNE Waehrung, waehrend
    # die Prognose-Gruppen waehrungsspezifisch sein koennen (z.B. ARCOS/VODAFONE
    # in EUR und CHF). Ohne Dedup erzeugt eine Gegenpartei in zwei Waehrungen zwei
    # identische Keys -> StreamlitDuplicateElementKey (crashed den ganzen Tab).
    # Pro (iban, counterparty) gibt es daher genau einen Button; die
    # Waehrungszeilen bleiben in der Tabelle oben sichtbar.
    seen_suppress_keys: set = set()
    for b in bills["bills"]:
        cp = b["counterparty"]
        iban = b.get("iban")
        if not iban:
            continue
        dedup_key = (str(iban), cp)
        if dedup_key in seen_suppress_keys:
            continue
        seen_suppress_keys.add(dedup_key)
        col_info, btn = st.columns([4, 1])
        col_info.caption(
            f"{cp} · {b['next_due']} · {_format_eur(b['amount'])} {b['currency']}"
        )
        if btn.button(
            _tr("finance_ui.forecast.suppress_btn", "🚫 Aus Prognose"),
            key=f"finance_forecast_suppress_{abs(hash((str(iban), cp)))}",
            help=_tr("finance_ui.forecast.suppress_help", "Nur die Prognose; Buchungen bleiben erhalten."),
        ):
            _suppress_action(tools, iban, cp)
    _render_forecast_suppressed(tools, iban_filter)


def _render_forecast_audit(tools: Any, iban_filter: dict) -> None:
    """Abo-/Recurring-Audit: Kosten, Jahreskosten, Preisveraenderungen."""
    st.markdown(_tr("finance_ui.forecast.audit_title", "### Abonnement- & Wiederkehrende-Audit"))
    audit = tools.subscription_audit(dict(iban_filter))
    if not audit.get("success") or not audit.get("count"):
        st.info(_tr("finance_ui.forecast.audit_empty", "Keine wiederkehrenden Ausgaben erkannt."))
        return
    df = pd.DataFrame(
        [
            {
                _tr("finance_ui.forecast.col_counterparty", "Gegenseite"): g["counterparty"],
                _tr("finance_ui.forecast.col_category", "Kategorie"): g.get("category") or "—",
                _tr("finance_ui.forecast.col_currency", "Währung"): g["currency"],
                _tr("finance_ui.forecast.col_monthly", "Monatlich"): _format_eur(g["monthly_cost"]),
                _tr("finance_ui.forecast.col_annual", "Jährlich"): _format_eur(g["annual_cost"]),
                _tr("finance_ui.forecast.bills_col_cadence", "Turnus"): _forecast_cadence_label(g.get("cadence") or g.get("estimated_cadence"), g.get("period_n") or g.get("estimated_period_n")) if (g.get("cadence") or g.get("estimated_cadence")) else "—",
                _tr("finance_ui.forecast.bills_col_source", "Quelle"): _forecast_source_label(g.get("cadence_source")),
                _tr("finance_ui.forecast.col_last", "Letzte Zahlung"): g["last_seen"],
                _tr("finance_ui.forecast.col_price_change", "Preisänderung"): _format_price_change(g.get("price_change")),
                _tr("finance_ui.forecast.col_subscription", "Abo?"): "✅" if g.get("subscription_like") else "",
            }
            for g in audit["groups"]
        ]
    )
    st.dataframe(df, width='stretch', hide_index=True)
    if audit.get("total_monthly") is not None and audit.get("total_annual") is not None:
        col_t1, col_t2 = st.columns(2)
        col_t1.metric(_tr("finance_ui.forecast.audit_total_monthly", "Monatsgesamt"), _format_eur(audit["total_monthly"]))
        col_t2.metric(_tr("finance_ui.forecast.audit_total_annual", "Jahresgesamt"), _format_eur(audit["total_annual"]))
    # AP3: je Gruppe reversible Prognose-Unterdrueckung (Write-Tool).
    # Deduplizierung (Fix 2026-10-02, vgl. docs/03_FINANCE_MODULE.md 23.6):
    # Audit-Gruppen sind waehrungsspezifisch, der Key basiert auf (iban, cp)
    # OHNE Waehrung -> gleiche Gegenpartei in zwei Waehrungen erzeugt zwei
    # identische Keys (StreamlitDuplicateElementKey). Pro (iban, cp) ein Button.
    seen_audit_keys: set = set()
    for g in audit["groups"]:
        cp = g["counterparty"]
        iban = g.get("iban")
        if not iban:
            continue
        dedup_key = (str(iban), cp)
        if dedup_key in seen_audit_keys:
            continue
        seen_audit_keys.add(dedup_key)
        col_info, btn = st.columns([4, 1])
        col_info.caption(f"{cp} · {_format_eur(g['monthly_cost'])}/Monat {g['currency']}")
        if btn.button(
            _tr("finance_ui.forecast.suppress_btn", "🚫 Aus Prognose"),
            key=f"finance_forecast_audit_suppress_{abs(hash((str(iban), cp)))}",
            help=_tr("finance_ui.forecast.suppress_help", "Nur die Prognose; Buchungen bleiben erhalten."),
        ):
            _suppress_action(tools, iban, cp)
    _render_forecast_suppressed(tools, iban_filter)


# ---------------------------------------------------------------------------
# Sub-Tab: Kategorisierung
# ---------------------------------------------------------------------------


def _render_categorization_tab(db: FinanceDB) -> None:
    st.subheader(_tr("finance_ui.categorization.subheader", "🏷️ Kategorisierung"))
    st.caption(
        _tr(
            "finance_ui.categorization.caption",
            "Nachhaltig: einmal kategorisiert mit 'als Regel speichern' -> alle zukuenftigen + bisherigen Buchungen derselben Counterparty werden automatisch zugewiesen. Vorschlaege kommen vom LLM, akzeptiert oder korrigiert wird hier.",
        )
    )

    # --- Kategorien-Verwaltung ---
    with st.expander(_tr("finance_ui.categorization.manage_categories", "Kategorien verwalten"), expanded=False):
        cats = db.list_categories()
        if cats:
            import pandas as pd

            st.dataframe(
                pd.DataFrame(
                    [{"ID": c.id, "Name": c.name, "Typ": c.kind, "Farbe": c.color or ""} for c in cats]
                ),
                width='stretch',
                hide_index=True,
            )
        with st.form("finance_new_category"):
            cols = st.columns([3, 2, 2, 1])
            new_name = cols[0].text_input(_tr("finance_ui.categorization.new_category", "Neue Kategorie"), key="finance_new_cat_name")
            new_kind = cols[1].selectbox(
                _tr("finance_ui.categorization.type_label", "Typ"), ["expense", "income", "transfer"], key="finance_new_cat_kind"
            )
            new_color = cols[2].color_picker(_tr("finance_ui.categorization.color_label", "Farbe"), value="#3498db", key="finance_new_cat_color")
            submitted = cols[3].form_submit_button(_tr("finance_ui.categorization.create_button", "➕ Anlegen"))
            if submitted and new_name.strip():
                db.upsert_category(name=new_name.strip(), kind=new_kind, color=new_color)
                st.success(_tr("finance_ui.categorization.category_saved", "Kategorie '{name}' angelegt/aktualisiert.", name=new_name))
                st.rerun()

    # --- Aktive Auto-Regeln ---
    with st.expander(_tr("finance_ui.categorization.active_rules", "Aktive Auto-Regeln"), expanded=False):
        rules = db.list_rules()
        if not rules:
            st.info(_tr("finance_ui.categorization.no_rules", "Keine Regeln aktiv. Wenn du unten eine Buchung mit 'Als Regel speichern' kategorisierst, erscheint sie hier."))
        else:
            import pandas as pd

            df_r = pd.DataFrame(
                [
                    {
                        "ID": r.id,
                        "Match-IBAN": r.match_iban or "",
                        "Match-Counterparty": r.match_counterparty or "",
                        "Kategorie": r.category_name or "",
                    }
                    for r in rules
                ]
            )
            st.dataframe(df_r, width='stretch', hide_index=True)
            del_id = st.number_input(
                _tr("finance_ui.categorization.rule_delete_id", "Regel-ID loeschen"), min_value=0, step=1, value=0, key="finance_rule_delete"
            )
            if st.button(_tr("finance_ui.categorization.delete_rule", "🗑️ Regel loeschen"), key="finance_rule_delete_btn"):
                if del_id > 0:
                    db.delete_rule(int(del_id))
                    st.success(_tr("finance_ui.categorization.rule_deleted", "Regel geloescht."))
                    st.rerun()

        if st.button(_tr("finance_ui.categorization.apply_rules", "🔄 Regeln auf existierende Buchungen anwenden (Backfill)"), key="finance_rules_apply"):
            applied = db.apply_rules(only_uncategorized=True)
            st.success(_tr("finance_ui.categorization.rules_applied", "{count} Buchung(en) durch Regeln zugewiesen.", count=applied))
            st.rerun()

    # --- LLM-Vorschläge für unkategorisierte Buchungen ---
    st.markdown(_tr("finance_ui.categorization.uncategorized", "### Unkategorisierte Buchungen"))
    uncategorized = db.list_uncategorized(limit=200)
    if not uncategorized:
        st.success(_tr("finance_ui.categorization.all_categorized", "✅ Alle Buchungen sind kategorisiert."))
        return

    st.caption(_tr("finance_ui.categorization.uncategorized_caption", "{count} unkategorisierte Buchung(en) (Limit: 200).", count=len(uncategorized)))
    st.caption(_tr("finance_ui.categorization.internal_transfers_hidden", "Interne Transfers werden hier bewusst ausgeblendet."))

    col_a, col_b = st.columns([2, 1])
    # Default-Batch-Groesse strukturell aus n_ctx ableiten -- so nutzt der
    # Categorizer den Kontext maximal aus, ohne zu uebersteuern.
    from finance.categorizer import recommended_batch_size

    llm_for_hint = _get_llm_client()
    n_ctx_hint = getattr(llm_for_hint, "_cached_n_ctx", None) if llm_for_hint else None
    default_batch = recommended_batch_size(int(n_ctx_hint) if isinstance(n_ctx_hint, int) and n_ctx_hint > 0 else 16384)
    default_batch = max(5, min(50, default_batch))  # UI-Slider-Grenzen einhalten
    batch_size = col_a.slider(
        _tr("finance_ui.categorization.batch_size_label", "Batch-Groesse fuer LLM-Vorschlaege"),
        5,
        50,
        default_batch,
        key="finance_cat_batch",
        help=_tr("finance_ui.categorization.batch_size_help", "Default {batch} aus n_ctx={nctx} abgeleitet (maximale Kontext-Auslastung).", batch=default_batch, nctx=n_ctx_hint or '?'),
    )
    if col_b.button(_tr("finance_ui.categorization.suggest_button", "🤖 LLM-Vorschlaege holen"), type="primary", key="finance_cat_suggest"):
        llm = _get_llm_client()
        if llm is None:
            st.error(_tr("finance_ui.categorization.llm_missing", "❌ LLM nicht initialisiert. Bitte AI-System in der Sidebar laden."))
        else:
            try:
                from finance.categorizer import FinanceCategorizer

                cat = FinanceCategorizer(llm_client=llm, db=db)
                with st.spinner(_tr("finance_ui.categorization.llm_spinner", "LLM kategorisiert (strukturiert via GBNF)...")):
                    suggestions = cat.suggest(limit=batch_size)
                st.session_state["finance_cat_suggestions"] = [s.model_dump() for s in suggestions]
                if not suggestions:
                    st.warning(_tr("finance_ui.categorization.no_suggestions", "Keine Vorschlaege erhalten."))
            except Exception as exc:
                logger.exception("LLM categorization failed")
                st.error(_tr("finance_ui.categorization.llm_failed", "❌ LLM-Kategorisierung fehlgeschlagen: {error}", error=exc))

    # Bestehende Vorschläge anzeigen + Editier-/Übernahme-Workflow
    sug_state = st.session_state.get("finance_cat_suggestions") or []
    if sug_state:
        st.markdown(_tr("finance_ui.categorization.suggestions_header", "#### LLM-Vorschlaege - pruefen, ggf. korrigieren, uebernehmen"))
        sug_by_id = {int(s["transaction_id"]): s for s in sug_state}
        # Mapping tx_id  Buchungs-Anzeige
        tx_by_id = {t.id: t for t in uncategorized}
        editable_rows = []
        for tx_id, sug in sug_by_id.items():
            tx = tx_by_id.get(tx_id)
            if tx is None:
                continue
            editable_rows.append(
                {
                    "tx_id": tx_id,
                    "Datum": tx.booking_date,
                    "Betrag": tx.amount_cents / 100.0,
                    "Natur": tx.transaction_nature,
                    "Counterparty": tx.counterparty or "",
                    "Zweck": (tx.purpose or "")[:80],
                    "LLM-Kategorie": sug["category"],
                    "Confidence": sug.get("confidence", 0.7),
                    "Als Regel": bool(sug.get("create_rule", False)),
                    "Übernehmen": True,
                }
            )
        if editable_rows:
            import pandas as pd

            df_sug = pd.DataFrame(editable_rows)
            edited = st.data_editor(
                df_sug,
                width='stretch',
                hide_index=True,
                key="finance_cat_editor",
                disabled=["tx_id", "Datum", "Betrag", "Natur", "Counterparty", "Zweck", "Confidence"],
            )
            if st.button(_tr("finance_ui.categorization.apply_selected", "✅ Markierte uebernehmen"), type="primary", key="finance_cat_apply"):
                applied_count = 0
                rules_count = 0
                for _, row in edited.iterrows():
                    if not bool(row["Übernehmen"]):
                        continue
                    tx_id = int(row["tx_id"])
                    cat_name = str(row["LLM-Kategorie"]).strip()
                    if not cat_name:
                        continue
                    tx = tx_by_id.get(tx_id)
                    kind = "income" if tx and tx.amount_cents > 0 else "expense"
                    cat_id = db.upsert_category(name=cat_name, kind=kind, overwrite_kind=False)
                    db.assign_category(tx_id, cat_id, source="user", confidence=1.0)
                    applied_count += 1
                    if bool(row["Als Regel"]) and tx is not None:
                        if tx.counterparty_iban:
                            db.upsert_rule(category_id=cat_id, match_iban=tx.counterparty_iban)
                            rules_count += 1
                        elif tx.counterparty:
                            db.upsert_rule(category_id=cat_id, match_counterparty=tx.counterparty)
                            rules_count += 1
                if rules_count:
                    extra = db.apply_rules(only_uncategorized=True)
                    st.success(
                        _tr(
                            "finance_ui.categorization.success_with_rules",
                            "✅ {applied} uebernommen, {rules} Regel(n) angelegt, {extra} weitere Buchungen rueckwirkend zugewiesen.",
                            applied=applied_count,
                            rules=rules_count,
                            extra=extra,
                        )
                    )
                else:
                    st.success(_tr("finance_ui.categorization.success_applied", "✅ {count} Buchung(en) kategorisiert.", count=applied_count))
                st.session_state.pop("finance_cat_suggestions", None)
                st.rerun()

    # --- Manuelle Schnell-Zuweisung ohne LLM ---
    with st.expander(_tr("finance_ui.categorization.manual_assignment", "Manuelle Zuweisung"), expanded=False):
        import pandas as pd

        df_uc = pd.DataFrame(
            [
                {
                    "ID": t.id,
                    "Datum": t.booking_date,
                    "Betrag": t.amount_cents / 100.0,
                    "Natur": t.transaction_nature,
                    "Counterparty": t.counterparty or "",
                    "Zweck": (t.purpose or "")[:80],
                }
                for t in uncategorized[:50]
            ]
        )
        st.dataframe(df_uc, width='stretch', hide_index=True)
        cats = db.list_categories()
        cat_names = [c.name for c in cats]
        if not cat_names:
            st.info(_tr("finance_ui.categorization.create_categories_first", "Bitte zuerst Kategorien anlegen (oben)."))
            return
        cols = st.columns([1, 2, 1, 1])
        manual_id = cols[0].number_input(_tr("finance_ui.categorization.manual_tx", "Tx-ID"), min_value=0, step=1, value=0, key="finance_manual_tx")
        manual_cat = cols[1].selectbox(_tr("finance_ui.categorization.manual_category", "Kategorie"), cat_names, key="finance_manual_cat")
        manual_rule = cols[2].checkbox(_tr("finance_ui.categorization.manual_rule", "Als Regel"), key="finance_manual_rule")
        if cols[3].button(_tr("finance_ui.categorization.assign_button", "Zuweisen"), key="finance_manual_btn"):
            if manual_id > 0:
                tx = db.get_transaction(int(manual_id))
                if tx is None:
                    st.error(_tr("finance_ui.categorization.tx_not_found", "Tx-ID nicht gefunden."))
                else:
                    kind = "income" if tx.amount_cents > 0 else "expense"
                    cat_id = db.upsert_category(name=manual_cat, kind=kind, overwrite_kind=False)
                    db.assign_category(tx.id, cat_id, source="user", confidence=1.0)
                    rules_extra = 0
                    if manual_rule:
                        if tx.counterparty_iban:
                            db.upsert_rule(category_id=cat_id, match_iban=tx.counterparty_iban)
                            rules_extra = db.apply_rules(only_uncategorized=True)
                        elif tx.counterparty:
                            db.upsert_rule(category_id=cat_id, match_counterparty=tx.counterparty)
                            rules_extra = db.apply_rules(only_uncategorized=True)
                    msg = _tr("finance_ui.categorization.assigned_with_rules", "Zugewiesen. {count} weitere durch Regel.", count=rules_extra)
                    st.success(msg)
                    st.rerun()


# ---------------------------------------------------------------------------
# Sub-Tab: Budgets
# ---------------------------------------------------------------------------


def _render_budgets_tab(db: FinanceDB) -> None:
    st.subheader(_tr("finance_ui.budgets.subheader", "🎯 Budgets"))
    st.caption(
        _tr(
            "finance_ui.budgets.caption",
            "Monatliche Haushaltslimits in {currency}. Budgets und Istwerte sind positiv; andere Währungen werden nicht eingerechnet.",
            currency=DEFAULT_CURRENCY,
        )
    )
    cats = db.list_categories()
    if not cats:
        st.info(_tr("finance_ui.budgets.need_categories", "Bitte zuerst Kategorien im Tab 'Kategorisierung' anlegen."))
        return

    # --- Neues / aktualisiertes Budget ---
    with st.form("finance_budget_form"):
        cols = st.columns([3, 2, 2, 1])
        cat_name = cols[0].selectbox(
            _tr("finance_ui.budgets.category_label", "Kategorie"), [c.name for c in cats], key="finance_budget_cat"
        )
        from datetime import date as _date

        month = cols[1].text_input(
            _tr("finance_ui.budgets.month_label", "Monat (YYYY-MM)"),
            value=_date.today().strftime("%Y-%m"),
            key="finance_budget_month",
        )
        amount = cols[2].number_input(
            _tr("finance_ui.budgets.amount_label", "Betrag ({currency})", currency=DEFAULT_CURRENCY),
            min_value=0.0,
            value=400.0,
            step=10.0,
            format="%.2f",
            key="finance_budget_amount",
        )
        ok = cols[3].form_submit_button(_tr("finance_ui.budgets.set_budget_button", "💾 Setzen"))
        if ok:
            from finance.db_schema import _to_cents

            cat = next((c for c in cats if c.name == cat_name), None)
            if cat is None:
                st.error(_tr("finance_ui.budgets.category_not_found", "Kategorie nicht gefunden."))
            elif not _valid_month(month):
                st.error(_tr("finance_ui.validation.month", "Bitte einen gültigen Monat im Format YYYY-MM eingeben."))
            else:
                db.upsert_budget(
                    category_id=cat.id, month=month, budget_cents=_to_cents(amount)
                )
                st.success(_tr("finance_ui.budgets.budget_set_success", "Budget gesetzt: {category} / {month} = {amount}", category=cat_name, month=month, amount=_format_eur(amount)))
                st.rerun()

    # --- Budget-Liste ---
    budgets = db.list_budgets()
    if not budgets:
        st.info(_tr("finance_ui.budgets.none", "Noch keine Budgets gesetzt."))
        return
    import pandas as pd

    df_b = pd.DataFrame(
        [
            {
                "ID": b.id,
                "Monat": b.month,
                "Kategorie": b.category_name or "?",
                f"Budget ({DEFAULT_CURRENCY})": b.budget_cents / 100.0,
            }
            for b in budgets
        ]
    )
    st.dataframe(df_b, width='stretch', hide_index=True)

    # --- Soll/Ist für aktuellen / wählbaren Monat ---
    st.markdown(_tr("finance_ui.budgets.target_actual", "### Soll / Ist"))
    sel_month = st.text_input(
        _tr("finance_ui.budgets.eval_month_label", "Monat fuer Auswertung"),
        value=date.today().strftime("%Y-%m"),
        key="finance_budget_status_month",
    )
    if not _valid_month(sel_month):
        st.error(_tr("finance_ui.validation.month", "Bitte einen gültigen Monat im Format YYYY-MM eingeben."))
        return
    status = db.budget_status(sel_month)
    if not status:
        st.info(_tr("finance_ui.budgets.no_data_for_month", "Keine Budget-Daten fuer {month}.", month=sel_month))
        return
    df_st = pd.DataFrame(
        [
            {
                "Kategorie": s["category"],
                "Typ": s["kind"],
                f"Budget ({DEFAULT_CURRENCY})": s["budget_cents"] / 100.0,
                f"Ist ({DEFAULT_CURRENCY})": s["actual_cents"] / 100.0,
                f"Verbleibend ({DEFAULT_CURRENCY})": s["remaining_cents"] / 100.0,
                "Buchungen": s["tx_count"],
            }
            for s in status
        ]
    )
    st.dataframe(df_st, width='stretch', hide_index=True)

    import plotly.graph_objects as go

    # Plot: Soll vs Ist je Kategorie
    fig = go.Figure()
    fig.add_bar(name="Budget", x=df_st["Kategorie"], y=df_st[f"Budget ({DEFAULT_CURRENCY})"], marker_color="#3498db")
    fig.add_bar(name="Ist", x=df_st["Kategorie"], y=df_st[f"Ist ({DEFAULT_CURRENCY})"], marker_color="#e67e22")
    fig.update_layout(
        barmode="group", title=_tr("finance_ui.budgets.chart_title", "Soll vs. Ist - {month}", month=sel_month), yaxis_title=DEFAULT_CURRENCY
    )
    st.plotly_chart(fig, width='stretch')


# ---------------------------------------------------------------------------
# Sub-Tab: Sparziele (Sinking Funds, Finance SOTA Phase 2)
# ---------------------------------------------------------------------------

_GOAL_STATUS_KEYS: tuple[tuple[str, str], ...] = (
    ("active", "finance_ui.goals.status_active"),
    ("paused", "finance_ui.goals.status_paused"),
    ("achieved", "finance_ui.goals.status_achieved"),
    ("archived", "finance_ui.goals.status_archived"),
)


def _goal_status_label(status: Any) -> str:
    """i18n-Label für einen Ziel-Status (unbekannter Status: Rohwert)."""
    text = str(status or "").strip()
    for value, key in _GOAL_STATUS_KEYS:
        if value == text:
            return _tr(key, value)
    return text


def _validate_goal_form(name: Any, target_amount: Any) -> Optional[str]:
    """Validiert das Anlege-Formular; liefert i18n-Fehler-Key oder ``None``."""
    if not str(name or "").strip():
        return "finance_ui.goals.name_required"
    try:
        amount = float(target_amount)
    except (TypeError, ValueError):
        return "finance_ui.goals.target_invalid"
    if not amount > 0:
        return "finance_ui.goals.target_invalid"
    return None


def _goal_form_error_text(error_key: Optional[str]) -> str:
    """i18n-Fehlertext zu einem Fehler-Key aus ``_validate_goal_form``."""
    if error_key == "finance_ui.goals.name_required":
        return _tr("finance_ui.goals.name_required", "Name und Konto sind erforderlich.")
    return _tr("finance_ui.goals.target_invalid", "Zielbetrag muss positiv sein.")


def _progress_amount(progress: Any, key: str) -> Optional[float]:
    """Cents-Feld eines ``goal_progress``-Dicts in Betrag (None wenn nicht numerisch)."""
    if not isinstance(progress, dict):
        return None
    cents = progress.get(key)
    if isinstance(cents, bool) or not isinstance(cents, (int, float)):
        return None
    return round(float(cents) / 100.0, 2)


def _fmt_money(value: Any) -> str:
    """None-/Fehler-sichere Mengendarstellung (2 Nachkommastellen, DE-Format)."""
    try:
        return _format_eur(float(value))
    except (TypeError, ValueError):
        return "–"


def _goal_table_rows(items: Any) -> list[dict[str, Any]]:
    """Zeilen für die Ziel-Liste aus ``list_goals``-Items (rein, testbar)."""
    rows: list[dict[str, Any]] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        goal = item.get("goal") or {}
        progress = item.get("progress") or {}
        rows.append(
            {
                _tr("finance_ui.goals.col_name", "Name"): str(goal.get("name") or ""),
                _tr("finance_ui.goals.col_account", "Konto"): str(goal.get("iban") or ""),
                _tr("finance_ui.forecast.col_currency", "Währung"): str(goal.get("currency") or ""),
                _tr("finance_ui.goals.col_target", "Ziel"): goal.get("target_amount"),
                _tr("finance_ui.goals.col_saved", "Gespart"): _progress_amount(progress, "progress_cents"),
                _tr("finance_ui.goals.col_remaining", "Offen"): _progress_amount(progress, "remaining_cents"),
                _tr("finance_ui.goals.col_pct", "%"): progress.get("progress_pct"),
                _tr("finance_ui.goals.col_rate", "Monatsrate"): goal.get("monthly_rate"),
                _tr("finance_ui.goals.col_target_date", "Zieldatum"): str(goal.get("target_date") or ""),
                _tr("finance_ui.goals.col_status", "Status"): _goal_status_label(goal.get("status")),
            }
        )
    return rows


def _candidate_table_rows(candidates: Any) -> list[dict[str, Any]]:
    """Zeilen für die Kandidaten-Tabelle aus ``suggest_goal_candidates`` (rein, testbar)."""
    rows: list[dict[str, Any]] = []
    for candidate in candidates or []:
        if not isinstance(candidate, dict):
            continue
        rows.append(
            {
                _tr("finance_ui.goals.candidates_col_counterparty", "Gegenseite"): str(candidate.get("counterparty") or ""),
                _tr("finance_ui.forecast.col_currency", "Währung"): str(candidate.get("currency") or ""),
                _tr("finance_ui.goals.candidates_col_occurrences", "Vorkommen"): candidate.get("occurrences"),
                _tr("finance_ui.goals.candidates_col_avg", "Ø Betrag"): candidate.get("average_amount"),
                _tr("finance_ui.goals.candidates_col_monthly", "Monats-Äquivalent"): candidate.get("monthly_equivalent"),
            }
        )
    return rows


def _assignable_transactions(txs: Any, assigned_ids: Any) -> list:
    """Buchungen, die noch keinem Ziel zugeordnet sind (Reihenfolge bleibt erhalten).

    ``assigned_ids`` akzeptiert IDs (``int``) und/oder Objekte mit ``.id``.
    """
    assigned: set = set()
    for entry in assigned_ids or []:
        tx_id = entry if isinstance(entry, int) and not isinstance(entry, bool) else getattr(entry, "id", None)
        if tx_id is not None:
            assigned.add(tx_id)
    options = []
    for tx in txs or []:
        tx_id = getattr(tx, "id", None)
        if tx_id is not None and tx_id not in assigned:
            options.append(tx)
    return options


def _transaction_option_label(tx: Any) -> str:
    """Selectbox-Label einer Buchung: ``Datum · Gegenseite (±Betrag)``."""
    if isinstance(tx.amount_cents, bool) or not isinstance(tx.amount_cents, (int, float)):
        amount_text = "0.00"
    else:
        amount = tx.amount_cents / 100.0
        sign = "+" if amount > 0 else ("-" if amount < 0 else "")
        amount_text = f"{sign}{_fmt_money(abs(amount))}"
    return f"{tx.booking_date or '?'} · {tx.counterparty or ''} ({amount_text})"


def _candidate_goal_params(candidate: Any, iban: str) -> dict[str, Any]:
    """``upsert_goal``-Parameter aus einem Kandidaten-Vorschlag (rein, testbar).

    Ziel = Jahres-Äquivalent (Default), Monatsrate = Monats-Äquivalent;
    beide fallen auf den Ø-Betrag zurück.
    """
    candidate = candidate if isinstance(candidate, dict) else {}
    average = float(candidate.get("average_amount") or 0.0)
    target = candidate.get("annual_equivalent") or candidate.get("monthly_equivalent") or average
    rate = candidate.get("monthly_equivalent") or average
    return {
        "name": str(candidate.get("counterparty") or "").strip(),
        "iban": iban,
        "target_amount": round(float(target), 2),
        "monthly_rate": round(float(rate), 2),
    }


def _projection_headline_key(projection: Any) -> str:
    """i18n-Key der Haupt-Projektions-Nachricht (deterministische Priorität)."""
    if not isinstance(projection, dict):
        return "finance_ui.goals.projection_none"
    if projection.get("achieved"):
        return "finance_ui.goals.projection_achieved_now"
    if projection.get("overdue"):
        return "finance_ui.goals.projection_overdue"
    if projection.get("on_track") is True:
        return "finance_ui.goals.projection_on_track"
    if projection.get("on_track") is False:
        return "finance_ui.goals.projection_off_track"
    if projection.get("rate") is None:
        return "finance_ui.goals.projection_none"
    if projection.get("achieved_month"):
        return "finance_ui.goals.projection_achieved"
    if projection.get("months_left_at_rate") is not None:
        return "finance_ui.goals.projection_months_left"
    return "finance_ui.goals.projection_none"


def _projection_headline_text(projection: Any) -> str:
    """i18n-Text zur ``_projection_headline_key`` (mit Parametern)."""
    projection = projection if isinstance(projection, dict) else {}
    key = _projection_headline_key(projection)
    if key == "finance_ui.goals.projection_achieved_now":
        return _tr(key, "✅ Ziel bereits erreicht.")
    if key == "finance_ui.goals.projection_overdue":
        return _tr(
            key,
            "⚠️ Zieldatum ({date}) überschritten — Rest {remaining}",
            date=projection.get("target_date"),
            remaining=_fmt_money(projection.get("remaining")),
        )
    if key == "finance_ui.goals.projection_on_track":
        return _tr(key, "✅ On-Track")
    if key == "finance_ui.goals.projection_off_track":
        return _tr(key, "⚠️ Off-Track")
    if key == "finance_ui.goals.projection_achieved":
        return _tr(key, "✅ Ziel erreicht im Monat {month}", month=projection.get("achieved_month"))
    if key == "finance_ui.goals.projection_months_left":
        return _tr(key, "Noch {months} Monate bei geplanter Rate.", months=projection.get("months_left_at_rate"))
    return _tr(key, "Keine Rate (geplant oder aus Historie) — Projektion nicht möglich.")


def _render_goals_tab(db: FinanceDB) -> None:
    """Rendert den Sparziele-Sub-Tab (Sinking Funds, deterministisch)."""
    st.subheader(_tr("finance_ui.goals.subheader", "🎯 Sparziele (Sinking Funds)"))
    st.caption(
        _tr(
            "finance_ui.goals.caption",
            "Sparziele mit Zielbetrag, optionaler Monatsrate und Zieldatum. "
            "Fortschritt = Summe der zugeordneten Buchungen.",
        )
    )

    accounts = db.list_accounts()
    if not accounts:
        st.info(_tr("finance_ui.goals.need_accounts", "Keine Konten vorhanden. Bitte zuerst einen Kontoauszug importieren."))
        return

    from finance.tools import FinanceTools

    tools = FinanceTools(db)
    _render_goals_create_form(tools, accounts)
    _render_goals_list(db, tools)
    _render_goals_candidates(tools, accounts)


def _render_goals_create_form(tools: Any, accounts: list) -> None:
    st.markdown(_tr("finance_ui.goals.form_title", "### Neues Sparziel"))
    with st.form("finance_goals_create", clear_on_submit=True):
        name = st.text_input(
            _tr("finance_ui.goals.name", "Name"),
            placeholder=_tr("finance_ui.goals.name_placeholder", "z. B. Auto, Urlaub, Renovierung"),
            key="finance_goals_new_name",
        )
        account = st.selectbox(
            _tr("finance_ui.goals.account", "Konto"),
            [a.iban for a in accounts],
            key="finance_goals_new_iban",
        )
        target_amount = st.number_input(
            _tr("finance_ui.goals.target_amount", "Zielbetrag"),
            min_value=0.0,
            step=100.0,
            format="%.2f",
            key="finance_goals_new_target",
        )
        st.caption(
            _tr(
                "finance_ui.goals.monthly_rate_hint",
                "Geplante monatliche Einzahlung. Leer lassen = aus Beitrags-Historie schätzen.",
            )
        )
        monthly_rate = st.number_input(
            _tr("finance_ui.goals.monthly_rate", "Monatsrate (optional)"),
            min_value=0.0,
            step=50.0,
            format="%.2f",
            key="finance_goals_new_rate",
        )
        st.caption(
            _tr("finance_ui.goals.target_date_hint", "Datum, bis zu dem das Ziel erreicht sein soll (YYYY-MM-DD).")
        )
        target_date = st.text_input(_tr("finance_ui.goals.target_date", "Zieldatum (optional)"), key="finance_goals_new_date")
        notes = st.text_input(_tr("finance_ui.goals.notes", "Notizen (optional)"), key="finance_goals_new_notes")
        status = st.selectbox(
            _tr("finance_ui.goals.status", "Status"),
            ["active", "paused"],
            format_func=_goal_status_label,
            key="finance_goals_new_status",
        )
        submitted = st.form_submit_button(_tr("finance_ui.goals.create_button", "➕ Ziel anlegen"))

    if not submitted:
        return

    error_key = _validate_goal_form(name, target_amount)
    if error_key is not None:
        st.error(_goal_form_error_text(error_key))
        return

    params: dict[str, Any] = {
        "name": str(name).strip(),
        "iban": account,
        "currency": next(a.currency for a in accounts if a.iban == account),
        "target_amount": float(target_amount),
        "status": status,
    }
    if monthly_rate and float(monthly_rate) > 0:
        params["monthly_rate"] = float(monthly_rate)
    if str(target_date or "").strip():
        params["target_date"] = str(target_date).strip()
    if str(notes or "").strip():
        params["notes"] = str(notes).strip()

    result = tools.upsert_goal(params)
    if not result.get("success"):
        st.error(
            _tr("finance_ui.goals.save_error", "Ziel konnte nicht gespeichert werden: {error}", error=result.get("error"))
        )
        return
    st.success(_tr("finance_ui.goals.create_success", "Sparziel „{name}“ angelegt.", name=params["name"]))
    st.rerun()


def _render_goals_list(db: FinanceDB, tools: Any) -> None:
    result = tools.list_goals({})
    if not result.get("success"):
        st.error(
            _tr("finance_ui.goals.list_error", "Ziele konnten nicht geladen werden: {error}", error=result.get("error"))
        )
        return
    items: list = result.get("goals") or []
    if not items:
        st.info(_tr("finance_ui.goals.none", "Noch keine Sparziele angelegt."))
        return

    st.markdown(_tr("finance_ui.goals.goals_list_title", "### Deine Sparziele"))
    import pandas as pd

    st.dataframe(pd.DataFrame(_goal_table_rows(items)), width='stretch', hide_index=True)

    for item in items:
        goal = (item or {}).get("goal") or {}
        goal_id = goal.get("goal_id")
        if goal_id is None:
            continue
        with st.expander(str(goal.get("name") or f"Ziel {goal_id}")):
            _render_goal_detail(db, tools, goal)


def _render_goal_detail(db: FinanceDB, tools: Any, goal: dict[str, Any]) -> None:
    """Detail-Blatt eines Ziels: Status, Projektion, Beiträge, Zuordnung, Löschen."""
    goal_id: int = goal["goal_id"]
    name = str(goal.get("name") or "")

    # --- Status ---
    status_options = [value for value, _ in _GOAL_STATUS_KEYS]
    current = str(goal.get("status") or "active")
    if current not in status_options:
        current = "active"
    new_status = st.selectbox(
        _tr("finance_ui.goals.status", "Status"),
        status_options,
        index=status_options.index(current),
        format_func=_goal_status_label,
        key=f"finance_goals_status_{goal_id}",
    )
    if new_status != current:
        res = tools.set_goal_status({"goal_id": goal_id, "status": new_status})
        if res.get("success"):
            st.success(
                _tr(
                    "finance_ui.goals.status_changed",
                    "Status von „{name}“ → {status}.",
                    name=name,
                    status=_goal_status_label(new_status),
                )
            )
            st.rerun()
        st.error(_tr("finance_ui.goals.save_error", "Ziel konnte nicht gespeichert werden: {error}", error=res.get("error")))

    _render_goal_projection(tools, goal)
    _render_goal_contributions(tools, goal)
    _render_goal_assign(db, tools, goal)

    # --- Löschen (Frage + Button) ---
    st.caption(_tr("finance_ui.goals.delete_confirm", "Sparziel „{name}“ endgültig löschen?", name=name))
    if st.button(_tr("finance_ui.goals.delete_button", "🗑️"), key=f"finance_goals_delete_{goal_id}"):
        res = tools.delete_goal({"goal_id": goal_id})
        if res.get("success"):
            st.success(_tr("finance_ui.goals.delete_success", "Sparziel „{name}“ gelöscht.", name=name))
            st.rerun()
        st.error(_tr("finance_ui.goals.delete_error", "Löschen fehlgeschlagen: {error}", error=res.get("error")))


def _render_goal_projection(tools: Any, goal: dict[str, Any]) -> None:
    st.markdown(_tr("finance_ui.goals.projection_title", "### Projektion"))
    goal_id: int = goal["goal_id"]
    horizon = int(
        st.slider(
            _tr("finance_ui.goals.projection_horizon", "Horizont (Monate)"),
            1,
            60,
            24,
            key=f"finance_goals_horizon_{goal_id}",
        )
    )
    projection_scope = (goal_id, horizon)
    if st.button(
        _tr("finance_ui.goals.projection_button", "📈 Projektion berechnen"), key=f"finance_goals_project_{goal_id}"
    ):
        st.session_state[f"finance_goals_projection_request_{goal_id}"] = projection_scope
    if st.session_state.get(f"finance_goals_projection_request_{goal_id}") != projection_scope:
        return
    res = tools.project_goal({"goal_id": goal_id, "horizon_months": horizon})
    if not res.get("success"):
        st.error(_tr("finance_ui.goals.projection_error", "Projektion konnte nicht berechnet werden: {error}", error=res.get("error")))
        return

    projection = res.get("projection") or {}
    key = _projection_headline_key(projection)
    text = _projection_headline_text(projection)
    if key == "finance_ui.goals.projection_overdue":
        st.warning(text)
    elif key in (
        "finance_ui.goals.projection_on_track",
        "finance_ui.goals.projection_achieved_now",
        "finance_ui.goals.projection_achieved",
    ):
        st.success(text)
    else:
        st.info(text)

    if projection.get("rate") is not None:
        st.caption(f"{_tr('finance_ui.goals.col_rate', 'Monatsrate')}: {_fmt_money(projection.get('rate'))} {goal.get('currency') or ''}")
    if projection.get("required_rate_for_target_date") is not None:
        st.caption(
            _tr(
                "finance_ui.goals.projection_required_rate",
                "Erforderliche Rate bis {date}: {amount}/Monat",
                date=projection.get("target_date"),
                amount=_fmt_money(projection.get("required_rate_for_target_date")),
            )
        )
    series = [s for s in (projection.get("series") or []) if isinstance(s, dict)]
    if series:
        st.markdown(_tr("finance_ui.goals.projection_series_title", "#### Projektions-Verlauf"))
        import pandas as pd

        st.dataframe(
            pd.DataFrame(
                [
                    {
                        _tr("finance_ui.goals.projection_col_month", "Monat"): s.get("month"),
                        _tr("finance_ui.goals.projection_col_balance", "Stand"): s.get("balance"),
                    }
                    for s in series
                ]
            ),
            width='stretch',
            hide_index=True,
        )


def _render_goal_contributions(tools: Any, goal: dict[str, Any]) -> None:
    goal_id: int = goal["goal_id"]
    st.markdown(_tr("finance_ui.goals.contributions_title", "### Zugeordnete Beiträge"))
    res = tools.list_goal_contributions({"goal_id": goal_id})
    if not res.get("success"):
        st.error(
            _tr(
                "finance_ui.goals.contributions_error",
                "Beiträge konnten nicht geladen werden: {error}",
                error=res.get("error"),
            )
        )
        return
    contributions = [c for c in (res.get("contributions") or []) if isinstance(c, dict)]
    if not contributions:
        st.info(_tr("finance_ui.goals.contributions_empty", "Keine Buchungen diesem Ziel zugeordnet."))
        return

    import pandas as pd

    def _tx_field(contribution: dict[str, Any], field: str) -> Any:
        tx = contribution.get("transaction")
        return tx.get(field) if isinstance(tx, dict) else None

    st.dataframe(
        pd.DataFrame(
            [
                {
                    _tr("finance_ui.goals.contributions_col_date", "Datum"): _tx_field(c, "booking_date"),
                    _tr("finance_ui.goals.contributions_col_counterparty", "Gegenseite"): _tx_field(c, "counterparty"),
                    _tr("finance_ui.goals.contributions_col_amount", "Betrag"): c.get("amount"),
                }
                for c in contributions
            ]
        ),
        width='stretch',
        hide_index=True,
    )

    for c in contributions:
        tx_id = c.get("transaction_id")
        if tx_id is None:
            continue
        if st.button(
            "✖",
            key=f"finance_goals_unassign_{goal_id}_{tx_id}",
            help=f"{_tr('finance_ui.goals.unassign_button', 'Zuordnung aufheben')} #{tx_id}: {_tx_field(c, 'booking_date')} / {_tx_field(c, 'counterparty')}",
        ):
            res = tools.unassign_goal_contribution({"goal_id": goal_id, "transaction_id": tx_id})
            if res.get("success"):
                st.success(_tr("finance_ui.goals.unassign_success", "Beitrag entfernt."))
                st.rerun()
            st.error(_tr("finance_ui.goals.unassign_error", "Zuordnung konnte nicht aufgehoben werden: {error}", error=res.get("error")))


def _render_goal_assign(db: FinanceDB, tools: Any, goal: dict[str, Any]) -> None:
    goal_id: int = goal["goal_id"]
    st.markdown(_tr("finance_ui.goals.assign_title", "### Beitrag zuordnen"))
    res = tools.list_goal_contributions({"goal_id": goal_id})
    if not res.get("success"):
        st.error(_tr("finance_ui.goals.assign_error", "Zuordnung fehlgeschlagen: {error}", error=res.get("error")))
        return
    assigned_ids = set(db.assigned_transaction_ids())

    iban = str(goal.get("iban") or "").strip()
    account = next((a for a in db.list_accounts() if str(a.iban or "").strip() == iban), None)
    if account is None:
        st.error(
            _tr("finance_ui.goals.assign_error", "Zuordnung fehlgeschlagen: {error}", error="Konto nicht gefunden")
        )
        return
    txs = db.query_transactions(account_id=account.id, limit=500)
    options = _assignable_transactions(txs, assigned_ids)
    if not options:
        st.info(_tr("finance_ui.goals.assign_empty", "Keine freien Buchungen auf diesem Konto."))
        return

    options_by_id = {tx.id: tx for tx in options}
    selected_id = st.selectbox(
        _tr("finance_ui.goals.assign_select", "Buchung"),
        list(options_by_id),
        format_func=lambda tx_id: f"#{tx_id} · {_transaction_option_label(options_by_id[tx_id])}",
        key=f"finance_goals_assign_select_{goal_id}",
    )
    if st.button(
        _tr("finance_ui.goals.assign_button", "➕ Zuordnen"), key=f"finance_goals_assign_btn_{goal_id}"
    ):
        tx = options_by_id[selected_id]
        res = tools.assign_goal_contribution({"goal_id": goal_id, "transaction_id": tx.id})
        if res.get("success"):
            st.success(
                _tr(
                    "finance_ui.goals.assign_success",
                    "Buchung „{date}“ ({counterparty}) zugeordnet.",
                    date=str(tx.booking_date or ""),
                    counterparty=str(tx.counterparty or ""),
                )
            )
            st.rerun()
        st.error(_tr("finance_ui.goals.assign_error", "Zuordnung fehlgeschlagen: {error}", error=res.get("error")))


def _render_goals_candidates(tools: Any, accounts: list) -> None:
    st.markdown(_tr("finance_ui.goals.candidates_title", "### Vorschläge aus deinen Buchungen"))
    st.caption(_tr("finance_ui.goals.candidates_caption", "Wiederkehrende Auszahlungen, die ein Sparziel sein könnten."))
    iban = st.selectbox(
        _tr("finance_ui.goals.account", "Konto"),
        [a.iban for a in accounts],
        key="finance_goals_cand_iban",
    )
    if not iban:
        return
    cache_key = "finance_goals_candidates_result"
    if st.button(
        _tr("finance_ui.goals.candidates_button", "🔍 Kandidaten ermitteln"), key="finance_goals_cand_run"
    ):
        st.session_state[cache_key] = {
            "iban": iban,
            "result": tools.suggest_goal_candidates({"iban": iban, "min_occurrences": 3}),
        }
    cached = st.session_state.get(cache_key)
    if not cached or cached.get("iban") != iban:
        return
    res = cached["result"]
    if not res.get("success"):
        st.error(_tr("finance_ui.goals.candidates_error", "Kandidaten konnten nicht ermittelt werden: {error}", error=res.get("error")))
        return
    candidates = [c for c in (res.get("candidates") or []) if isinstance(c, dict)]
    if not candidates:
        st.info(_tr("finance_ui.goals.candidates_empty", "Keine wiederkehrenden Muster gefunden."))
        return

    import pandas as pd

    st.dataframe(pd.DataFrame(_candidate_table_rows(candidates)), width='stretch', hide_index=True)

    for index, candidate in enumerate(candidates):
        if not st.button(
            _tr("finance_ui.goals.candidates_create", "➕ Als Ziel anlegen"),
            key=f"finance_goals_cand_use_{index}",
        ):
            continue
        params = _candidate_goal_params(candidate, iban)
        params["currency"] = candidate.get("currency") or next(a.currency for a in accounts if a.iban == iban)
        if not params["name"]:
            st.error(_tr("finance_ui.goals.name_required", "Name und Konto sind erforderlich."))
            continue
        if not params["target_amount"] > 0:
            st.error(_tr("finance_ui.goals.target_invalid", "Zielbetrag muss positiv sein."))
            continue
        created = tools.upsert_goal(params)
        if created.get("success"):
            st.session_state.pop(cache_key, None)
            st.success(
                _tr(
                    "finance_ui.goals.candidates_create_success",
                    "Sparziel ({target}) angelegt.",
                    target=_fmt_money(params["target_amount"]),
                )
            )
            st.rerun()
        st.error(
            _tr("finance_ui.goals.candidates_create_error", "Ziel konnte nicht angelegt werden: {error}", error=created.get("error"))
        )


# ---------------------------------------------------------------------------
# Sub-Tab: Buchungen (Detail-Liste)
# ---------------------------------------------------------------------------

def _render_transactions_tab(db: FinanceDB) -> None:
    st.subheader(_tr("finance_ui.transactions.subheader", "📋 Buchungen"))
    accounts = db.list_accounts()
    account_options = {f"{a.bank_name or '?'} — {a.iban}": a.id for a in accounts}
    account_options = {"(alle Konten)": None, **account_options}
    selected_label = st.selectbox(
        _tr("finance_ui.transactions.account_label", "Konto"), list(account_options.keys()), key="finance_tx_account"
    )
    account_id: Optional[int] = account_options[selected_label]

    col1, col2, col3 = st.columns(3)
    start = col1.date_input(_tr("finance_ui.transactions.date_from", "Von"), value=None, key="finance_tx_start")
    end = col2.date_input(_tr("finance_ui.transactions.date_to", "Bis"), value=None, key="finance_tx_end")
    counterparty = col3.text_input(_tr("finance_ui.transactions.counterparty_filter", "Gegenseite/Zweck enthaelt"), key="finance_tx_filter")
    if isinstance(start, date) and isinstance(end, date) and start > end:
        st.error(_tr("finance_ui.validation.date_range", "Das Von-Datum muss vor dem Bis-Datum liegen."))
        return

    rows = db.query_transactions(
        account_id=account_id,
        start_date=start.isoformat() if isinstance(start, date) else None,
        end_date=end.isoformat() if isinstance(end, date) else None,
        counterparty_like=counterparty or None,
        limit=500,
    )
    if not rows:
        st.info(_tr("finance_ui.transactions.empty", "Keine Buchungen passen zum Filter."))
        return
    import pandas as pd

    df = pd.DataFrame(
        [
            {
                "ID": t.id,
                "Löschen": False,
                "Datum": t.booking_date,
                "Wertstellung": t.value_date or "",
                "Betrag": t.amount_cents / 100.0,
                "Währ.": t.currency,
                "Natur": t.transaction_nature,
                "Gegenseite": t.counterparty or "",
                "Zweck": t.purpose or "",
                "Typ": t.booking_type or "",
                "Kategorie": t.category or "",
            }
            for t in rows
        ]
    )
    edited = st.data_editor(
        df,
        width='stretch',
        hide_index=True,
        key="finance_tx_editor",
        disabled=[
            "ID",
            "Datum",
            "Wertstellung",
            "Betrag",
            "Währ.",
            "Natur",
            "Gegenseite",
            "Zweck",
            "Typ",
            "Kategorie",
        ],
        column_config={
            "Löschen": st.column_config.CheckboxColumn(
                "Löschen",
                help="Markiere Buchungen, die dauerhaft aus der Finanz-DB gelöscht werden sollen.",
                default=False,
            ),
        },
    )

    selected_ids = [int(row["ID"]) for _, row in edited.iterrows() if bool(row["Löschen"])]
    if selected_ids:
        st.warning(
            _tr(
                "finance_ui.transactions.delete_warning",
                "{count} Buchung(en) zum Loeschen markiert. Loeschen ist dauerhaft und kann verknuepfte Kategorien/Transfers entfernen.",
                count=len(selected_ids),
            )
        )
        confirm = st.text_input(
            _tr("finance_ui.transactions.delete_confirm_input", "Sicherheitsbestaetigung: tippe LOESCHEN"),
            key="finance_tx_delete_confirm",
        )
        if st.button(_tr("finance_ui.transactions.delete_button", "🗑️ Markierte Buchungen loeschen"), type="secondary", key="finance_tx_delete_btn"):
            if confirm.strip().upper() != "LOESCHEN":
                st.error(_tr("finance_ui.transactions.delete_confirm_error", "Bitte exakt LOESCHEN eingeben, um den Vorgang zu bestaetigen."))
            else:
                deleted = 0
                for tx_id in selected_ids:
                    if db.delete_transaction(tx_id):
                        deleted += 1
                st.success(_tr("finance_ui.transactions.deleted_success", "{deleted} von {selected} markierten Buchungen geloescht.", deleted=deleted, selected=len(selected_ids)))
                st.rerun()

    st.caption(_tr("finance_ui.transactions.caption_rows", "{count} Buchungen (Limit: 500)", count=len(rows)))


# ---------------------------------------------------------------------------
# Sub-Tab: Transfers (Kreditkarten-Sammelbelastung u.a.)
# ---------------------------------------------------------------------------


def _apply_marked_links(db: FinanceDB, rows: pd.DataFrame) -> tuple[int, List[str]]:
    """Verknüpft alle markierten Kandidaten-Rows und meldet Fehler pro Zeile.

    Root-Cause-Fix 2026-09-11: DB-Fehler (z.B. ``UNIQUE constraint failed:
    transfer_links.incoming_tx_id`` bei mehrdeutigen Paaren) wurden zuvor
    nicht gefangen und crashten das gesamte Finance-Tab, weil nur
    ``ValueError`` behandelt wurde. Jetzt werden ``ValueError`` und alle
    ``sqlite3.DatabaseError`` (IntegrityError o. ä.) pro Zeile gesammelt und
    zurückgegeben -- keine silent-fallbacks: jede abgelehnte Zeile bleibt
    sichtbar und actionable (bestehende Verknüpfung erst lösen).

    Returns ``(linked_count, error_messages)``.
    """
    linked = 0
    errors: List[str] = []
    for _, row in rows.iterrows():
        if not bool(row["Verknüpfen"]):
            continue
        try:
            db.link_transfer(
                outgoing_tx_id=int(row["out_id"]),
                incoming_tx_id=int(row["in_id"]),
                source="user",
            )
            linked += 1
        except (ValueError, sqlite3.DatabaseError) as exc:
            errors.append(f"out={row['out_id']}/in={row['in_id']}: {exc}")
    return linked, errors


def _render_transfers_tab(db: FinanceDB) -> None:
    st.subheader(_tr("finance_ui.transfers.subheader", "🔁 Transfers zwischen eigenen Konten"))
    st.caption(
        _tr(
            "finance_ui.transfers.caption_overview",
            "Erkennt Geldbewegungen, die nur **zwischen deinen eigenen Konten** stattfinden (z.B. Kreditkartenabrechnung: -450 € auf Girokonto = +450 € auf Kreditkartenkonto). Wenn auf der Kreditkarte kein explizites +450 als Einzelbuchung vorliegt, wird der Ausgleich strukturell ueber Statement-Saldo + Datum erkannt. Verlinkte Buchungen werden in Cashflow-Berichten **nicht doppelt gezaehlt**, in den Buchungslisten aber weiter angezeigt. Auto-Erkennung: rein numerisch (Betrag, Vorzeichen, Statement-Saldo und Datum-Distanz), kein Pattern-Matching.",
        )
    )
    import pandas as pd

    # --- Aktive Verknüpfungen ---
    links = db.list_transfer_links()
    st.markdown(_tr("finance_ui.transfers.active_links", "### Aktive Verknuepfungen ({count})", count=len(links)))
    if links:
        df_links = pd.DataFrame(
            [
                {
                    "Link-ID": link.id,
                    "Datum (out)": link.outgoing_booking_date,
                    "Datum (in)": link.incoming_booking_date,
                    "Betrag (€)": (link.outgoing_amount_cents or 0) / 100.0,
                    "Aus IBAN": link.outgoing_account_iban,
                    "→ Auf IBAN": link.incoming_account_iban,
                    "Counterparty (out)": link.outgoing_counterparty or "—",
                    "Counterparty (in)": link.incoming_counterparty or "—",
                    "Confidence": f"{link.confidence:.2f}",
                    "Quelle": link.source,
                }
                for link in links
            ]
        )
        st.dataframe(df_links, width='stretch', hide_index=True)
        cols = st.columns([2, 1])
        del_id = cols[0].number_input(
            _tr("finance_ui.transfers.link_delete_input", "Link-ID loeschen"), min_value=0, step=1, value=0, key="finance_link_del_id"
        )
        if cols[1].button(_tr("finance_ui.transfers.link_delete_button", "🗑️ Verknuepfung loesen"), key="finance_link_del_btn"):
            if del_id > 0 and db.unlink_transfer(int(del_id)):
                st.success(_tr("finance_ui.transfers.link_deleted_success", "Verknuepfung {id} geloest.", id=int(del_id)))
                st.rerun()
    else:
        st.info(_tr("finance_ui.transfers.none_active", "Noch keine aktiven Transfer-Verknuepfungen."))

    # --- Kandidaten ---
    st.markdown(_tr("finance_ui.transfers.suggestions", "### Vorschlaege zur Verknuepfung"))
    cols = st.columns([2, 1])
    max_days = cols[0].slider(
        _tr("finance_ui.transfers.tolerance_window", "Toleranzfenster (Tage zwischen den beiden Buchungen)"),
        1, 14, 5, key="finance_link_window",
    )
    if cols[1].button(_tr("finance_ui.transfers.rescan_button", "🔍 Erneut suchen"), key="finance_link_rescan"):
        st.rerun()

    candidates = db.detect_transfer_candidates(max_days=max_days)
    if not candidates:
        st.success(_tr("finance_ui.transfers.no_candidates", "✅ Keine offenen Transfer-Kandidaten - alles erkannt oder nichts zu paaren."))
    else:
        st.caption(_tr("finance_ui.transfers.candidates_found", "{count} Kandidat(en) gefunden — verschiedene Konten, exakt entgegengesetzte Betraege.", count=len(candidates)))
        if any(
            int(c.get("incoming_alternatives", 0)) > 0
            or int(c.get("outgoing_alternatives", 0)) > 0
            for c in candidates
        ):
            st.warning(
                _tr(
                    "finance_ui.transfers.ambiguity_note",
                    "⚠️ Mehrdeutige Kandidaten: dieselbe Buchung kann hier mit mehreren Partnern erscheinen. Pro Seite kann nur EINE Verknüpfung bestehen (UNIQUE-Constraint) -- der zuerst verknüpfte Kandidat blockiert die anderen. Notwendigenfalls zuerst die bestehende Verknüpfung lösen (Link-ID oben).",
                )
            )
        df_c = pd.DataFrame(
            [
                {
                    "out_id": c["outgoing_tx_id"],
                    "in_id": c["incoming_tx_id"],
                    "Betrag (€)": c["amount_cents"] / 100.0,
                    "Datum (out)": c["outgoing_date"],
                    "Datum (in)": c["incoming_date"],
                    "Aus IBAN": c["outgoing_iban"],
                    "→ Auf IBAN": c["incoming_iban"],
                    "Counterparty (out)": c["outgoing_counterparty"] or "—",
                    "Counterparty (in)": c["incoming_counterparty"] or "—",
                    "Tage": int(c["day_diff"]),
                    "⚠️ in-Alternativen": int(c.get("incoming_alternatives", 0)),
                    "⚠️ out-Alternativen": int(c.get("outgoing_alternatives", 0)),
                    "Verknüpfen": False,
                }
                for c in candidates
            ]
        )
        edited = st.data_editor(
            df_c,
            width='stretch',
            hide_index=True,
            key="finance_link_editor",
            disabled=[
                "out_id", "in_id", "Betrag (€)", "Datum (out)", "Datum (in)",
                "Aus IBAN", "→ Auf IBAN", "Counterparty (out)", "Counterparty (in)", "Tage",
                "⚠️ in-Alternativen", "⚠️ out-Alternativen",
            ],
        )
        if st.button(_tr("finance_ui.transfers.apply_marked", "✅ Markierte als Transfer verknuepfen"), type="primary", key="finance_link_apply"):
            linked, errors = _apply_marked_links(db, edited)
            if linked:
                st.success(_tr("finance_ui.transfers.links_created", "✅ {count} Verknuepfung(en) angelegt.", count=linked))
            if errors:
                for e in errors:
                    st.error(e)
            if linked:
                st.rerun()

    st.markdown(_tr("finance_ui.transfers.open_settlement", "### Offene Kreditkarten-Ausgleiche (Ursachenanalyse)"))
    st.caption(
        _tr(
            "finance_ui.transfers.open_settlement_caption",
            "Diagnose offener Statement-Ausgleiche: keine Kandidaten, Kandidaten ausserhalb des Zuordnungsfensters oder Mehrdeutigkeiten. Rein strukturell, ohne Keywords.",
        )
    )
    gap_cols = st.columns([2, 2, 1])
    gap_window = gap_cols[0].slider(
        _tr("finance_ui.transfers.productive_window", "Produktives Zuordnungsfenster (Tage)"),
        14,
        120,
        45,
        key="finance_settlement_gap_window",
    )
    gap_extended = gap_cols[1].slider(
        _tr("finance_ui.transfers.extended_window", "Erweitertes Diagnosefenster (Tage)"),
        gap_window,
        365,
        180,
        key="finance_settlement_gap_extended",
    )
    if gap_cols[2].button(_tr("finance_ui.transfers.relink_button", "♻️ Re-Link"), key="finance_settlement_relink_btn"):
        relinked = _relink_transfers(db, productive_window_days=gap_window)
        st.success(_tr("finance_ui.transfers.relink_success", "{count} neue Verknuepfung(en) durch Re-Linking angelegt.", count=relinked))
        st.rerun()

    gaps = db.detect_statement_settlement_gaps(
        max_days_after_statement=gap_window,
        extended_search_days=gap_extended,
    )
    if not gaps:
        st.success(_tr("finance_ui.transfers.no_open_settlement", "✅ Keine offenen Kreditkarten-Statements ohne Ausgleichszuordnung."))
    else:
        status_labels = {
            "no_candidate": "Kein Kandidat",
            "candidate_out_of_window": "Nur außerhalb Fenster",
            "ambiguous_in_window": "Mehrdeutig im Fenster",
            "single_candidate_in_window": "Eindeutig im Fenster",
        }
        summary = {k: 0 for k in status_labels}
        for g in gaps:
            s = str(g.get("status") or "")
            if s in summary:
                summary[s] += 1

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Kein Kandidat", summary["no_candidate"])
        m2.metric("Außerhalb Fenster", summary["candidate_out_of_window"])
        m3.metric("Mehrdeutig", summary["ambiguous_in_window"])
        m4.metric("Eindeutig", summary["single_candidate_in_window"])

        df_gaps = pd.DataFrame(
            [
                {
                    "Statement-ID": g["statement_id"],
                    "Periodenende": g["period_end"],
                    "Saldo abs (€)": g["abs_closing_balance_cents"] / 100.0,
                    "Status": status_labels.get(g["status"], g["status"]),
                    "Kandidaten im Fenster": len(g["in_window_candidates"]),
                    "Kandidaten erweitert": len(g["extended_candidates"]),
                }
                for g in gaps
            ]
        )
        st.dataframe(df_gaps, width='stretch', hide_index=True)

        with st.expander(_tr("finance_ui.transfers.open_details", "Details zu offenen Faellen"), expanded=False):
            for g in gaps:
                st.markdown(
                    f"**Statement {g['statement_id']}** | Ende: {g['period_end']} | "
                    f"Saldo abs: {g['abs_closing_balance_cents'] / 100.0:.2f} € | "
                    f"Status: {status_labels.get(g['status'], g['status'])}"
                )
                if g["in_window_candidates"]:
                    st.caption(_tr("finance_ui.transfers.candidates_productive", "Kandidaten im produktiven Fenster"))
                    st.dataframe(pd.DataFrame(g["in_window_candidates"]), width='stretch', hide_index=True)
                if g["extended_candidates"] and not g["in_window_candidates"]:
                    st.caption(_tr("finance_ui.transfers.candidates_extended", "Nur erweiterte Kandidaten (ausserhalb produktivem Fenster)"))
                    st.dataframe(pd.DataFrame(g["extended_candidates"]), width='stretch', hide_index=True)


# ---------------------------------------------------------------------------
# Sub-Tab: Chat (Finance-only Function Calling)
# ---------------------------------------------------------------------------


_FINANCE_CHAT_HISTORY_KEY = "finance_chat_messages"
_FINANCE_DRAFT_INPUT_KEY = "finance_chat_draft_input"


def _normalize_followup_questions(raw: object) -> List[str]:
    if not isinstance(raw, list):
        return []
    normalized: List[str] = []
    for item in raw:
        if isinstance(item, str):
            cleaned = item.strip()
            if cleaned:
                normalized.append(cleaned)
    return normalized


def _hydrate_assistant_message_for_ui(msg: dict) -> tuple[str, List[str]]:
    display_content = msg.get("display_content")
    followup_questions = _normalize_followup_questions(msg.get("followup_questions"))

    if isinstance(display_content, str) and display_content.strip() and "followup_questions" in msg:
        return display_content, followup_questions

    cleaned_answer, extracted_followups = extract_followup_questions(msg.get("content", "") or "")
    display_content = (cleaned_answer or "").strip()
    followup_questions = _normalize_followup_questions(extracted_followups)
    msg["display_content"] = display_content
    msg["followup_questions"] = followup_questions
    return display_content, followup_questions


def _render_followup_buttons(followup_questions: List[str], *, key_prefix: str) -> None:
    if not followup_questions:
        return

    def _set_finance_chat_draft(text: str) -> None:
        st.session_state[_FINANCE_DRAFT_INPUT_KEY] = text

    column_count = min(2, len(followup_questions))
    cols = st.columns(column_count)
    for fq_idx, fq_text in enumerate(followup_questions):
        with cols[fq_idx % column_count]:
            button_label = fq_text if len(fq_text) <= 90 else fq_text[:87] + "..."
            st.button(
                f"➔ {button_label}",
                key=f"{key_prefix}_{fq_idx}",
                help=fq_text,
                width='stretch',
                on_click=_set_finance_chat_draft,
                args=(fq_text,),
            )


def _render_chat_tab() -> None:
    """Multi-Turn-Chat strikt auf finance_*-Tools beschränkt.

    Nutzt eine eigene FinanceChatEngine -- keine Verbindung zum Haupt-Chat-
    State, keine Berührung des RAG-Stores. Eigener Session-State-Key
    (``finance_chat_messages``) verhindert Vermischung mit dem normalen
    Chatverlauf.
    """
    st.subheader(_tr("finance_ui.chat.subheader", "💬 Finanz-Chat"))
    st.caption(
        _tr(
            "finance_ui.chat.caption",
            "Stelle Fragen zu deinen Konten, Buchungen, Budgets oder Transfers. Der Assistent nutzt ausschliesslich lokale Finance-Werkzeuge (kein Internet, kein RAG).",
        )
    )

    llm = _get_llm_client()
    if llm is None:
        st.warning(
            _tr(
                "finance_ui.chat.llm_missing",
                "LLM-Client noch nicht initialisiert. Oeffne den Haupt-Chat einmal, damit das Modell geladen wird.",
            )
        )
        return

    # Toolkit lazy holen (singleton aus chat_logic, falls vorhanden)
    chat_logic = st.session_state.get("chat_logic")
    toolkit = getattr(chat_logic, "agent_toolkit", None)
    if toolkit is None:
        st.error(
            _tr(
                "finance_ui.chat.toolkit_missing",
                "AgentToolkit nicht verfuegbar -- Hauptanwendung muss zuerst vollstaendig initialisiert sein.",
            )
        )
        return

    history: List[dict] = st.session_state.setdefault(_FINANCE_CHAT_HISTORY_KEY, [])

    def _reset_finance_chat_history() -> None:
        st.session_state[_FINANCE_CHAT_HISTORY_KEY] = []
        st.session_state[_FINANCE_DRAFT_INPUT_KEY] = ""

    # Chat-Verlauf rendern
    for i, msg in enumerate(history):
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                display_content, followup_questions = _hydrate_assistant_message_for_ui(msg)
                st.markdown(display_content)
                _render_followup_buttons(followup_questions, key_prefix=f"finance_followup_{i}")
            else:
                st.markdown(msg.get("content", ""))

    # Reset-Button neben Eingabe
    _, col_b = st.columns([5, 1])
    with col_b:
        st.button(
            _tr("finance_ui.chat.clear", "🧹 Verlauf"),
            help=_tr("finance_ui.chat.clear_help", "Finanz-Chat-Verlauf loeschen"),
            width='stretch',
            on_click=_reset_finance_chat_history,
        )

    # Freie Eingabe muss immer moeglich sein; Follow-up-Klicks befuellen nur den Draft.
    with st.form("finance_chat_input_form", clear_on_submit=False):
        user_input = st.text_input(
            _tr("finance_ui.chat.input", "Eigene Frage"),
            key=_FINANCE_DRAFT_INPUT_KEY,
            placeholder=_tr("finance_ui.chat.placeholder", "Frage zu deinen Finanzen ... (z.B. 'Wie viel habe ich im April fuer Lebensmittel ausgegeben?')"),
        )
        send_now = st.form_submit_button(_tr("finance_ui.chat.send", "Senden"), type="primary")

    if not send_now:
        return

    user_input = (user_input or "").strip()
    if not user_input:
        return

    # User message anzeigen + speichern
    history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Engine ausfuehren
    from finance.chat import FinanceChatEngine

    engine = FinanceChatEngine(
        llm_client=llm,
        toolkit=toolkit,
        max_tokens=4096,
        allow_python=False,
    )

    with st.chat_message("assistant"):
        with st.spinner("Analysiere Finanz-Daten ..."):
            # nur user/assistant-Verlauf an die Engine reichen
            result = engine.respond(user_input, history=history[:-1])

        display_answer = result.answer
        _, followup_questions = _hydrate_assistant_message_for_ui({"content": display_answer})

        st.markdown(display_answer)

        if result.trace.tool_calls:
            with st.expander(
                f"🔧 Tool-Aufrufe ({len(result.trace.tool_calls)} in "
                f"{result.trace.iterations} Iterationen)",
                expanded=False,
            ):
                for tc in result.trace.tool_calls:
                    icon = "✅" if tc["ok"] else "⚠️"
                    st.markdown(
                        f"{icon} **{tc['name']}** -- args: `{tc['args']}`"
                    )
        if result.trace.rejected_tools:
            st.warning(
                f"Modell hat versucht, nicht erlaubte Tools aufzurufen: "
                f"{', '.join(result.trace.rejected_tools)} (blockiert)."
            )

        _render_followup_buttons(
            followup_questions,
            key_prefix=f"finance_followup_live_{len(history)}",
        )

    history.append(
        {
            "role": "assistant",
            "content": display_answer,
            "display_content": display_answer,
            "followup_questions": followup_questions,
        }
    )


# ---------------------------------------------------------------------------
# Sub-Tab: Szenarien (What-if-Engine, Finance SOTA Phase 3)
# ---------------------------------------------------------------------------


def _scenario_assumption_label(kind: str, params: dict | None) -> str:
    """Menschenlesbare Kurzbeschreibung einer Annahme (pure — testbar)."""
    p = params if isinstance(params, dict) else {}
    try:
        if kind == "income_delta_pct":
            pct = float(p.get("pct", 0.0))
            return f"Einkommen {pct:+.1f} %"
        if kind == "category_monthly_delta_cents":
            amount = int(p.get("amount_cents", 0)) / 100.0
            cat = p.get("category_name") or ""
            suffix = f" ({cat})" if cat else ""
            return f"{DEFAULT_CURRENCY} {amount:+,.2f}/Monat{suffix}"
        if kind == "one_off":
            amount = int(p.get("amount_cents", 0)) / 100.0
            sign = "-" if p.get("kind") == "expense" else "+"
            return f"{sign}{DEFAULT_CURRENCY} {abs(amount):,.2f} am {p.get('due_date', '?')}"
        if kind == "start_balance_override":
            balance = int(p.get("balance_cents", 0)) / 100.0
            return f"Startsaldo {DEFAULT_CURRENCY} {balance:,.2f}"
    except (TypeError, ValueError):
        pass
    return str(kind)


def _scenario_metric_value(value: object, currency: str = DEFAULT_CURRENCY) -> str:
    """Formatiert eine Metrik für die Kartenzeile; None => 'n/a'."""
    if value is None:
        return "n/a"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{currency} {float(value):,.2f}"
    try:
        return f"{currency} {float(str(value)):,.2f}"
    except ValueError:
        return str(value)


def _render_scenarios_tab(db: FinanceDB) -> None:
    """Rendert den Szenarien-Subtab (Phase 3 What-if-Engine).

    Deterministisch: liest/schreibt ausschliesslich ueber die Phase-3-APIs
    von ``finance.tools.FinanceTools``; keine LLM-Komponente.
    """
    st.subheader(_tr("finance_ui.scenarios.subheader", "📊 Szenarien"))
    st.caption(
        _tr(
            "finance_ui.scenarios.caption",
            "What-If-Simulationen: typisierte Annahmen (Einkommen, Kategorien, Einmalkosten, Startsaldo) werden als Delta auf die Prognose-Baseline angewendet. Deterministisch — gleiche Eingaben liefern bit-gleiche Ausgaben.",
        )
    )

    from finance.tools import FinanceTools

    tools = FinanceTools(db)

    # --- Neues Szenario anlegen -------------------------------------------------
    with st.form("finance_scenario_form"):
        c1, c2, c3 = st.columns([4, 5, 1])
        new_name = c1.text_input(
            _tr("finance_ui.scenarios.name_label", "Name"),
            key="fin_scen_new_name",
        )
        new_desc = c2.text_input(
            _tr("finance_ui.scenarios.desc_label", "Beschreibung (optional)"),
            key="fin_scen_new_desc",
        )
        created = c3.form_submit_button(_tr("finance_ui.scenarios.create_button", "➕ Anlegen"))

    if created:
        name_val = str(new_name or "").strip()
        if not name_val:
            st.error(_tr("finance_ui.scenarios.name_required", "Bitte einen Szenario-Namen eingeben."))
        else:
            res = tools.create_scenario({"name": name_val, "description": str(new_desc or "").strip()})
            if res.get("success"):
                st.success(
                    _tr("finance_ui.scenarios.created_ok", "Szenario angelegt: {name}", name=name_val)
                )
                st.session_state.pop("fin_scen_draft_sid", None)
                st.rerun()
            else:
                st.error(_tr("finance_ui.scenarios.create_error", "Anlegen fehlgeschlagen: {error}", error=res.get("error")))

    # --- Szenario-Auswahl -------------------------------------------------------
    lst = tools.list_scenarios({})
    if not lst.get("success"):
        st.error(lst.get("error") or _tr("finance_ui.scenarios.list_error", "Szenarien konnten nicht geladen werden."))
        return
    scenarios: list[dict] = lst.get("scenarios") or []

    if not scenarios:
        st.info(_tr("finance_ui.scenarios.none", "Noch keine Szenarien angelegt — oben ein neues anlegen und Annahmen hinzufügen."))
        return

    options = [f"{s['name']} (#{s['id']})" for s in scenarios]
    sel_label = st.selectbox(
        _tr("finance_ui.scenarios.select_label", "Szenario"),
        options,
        key="fin_scen_select",
    )
    selected: dict | None = next((s for s in scenarios if f"{s['name']} (#{s['id']})" == sel_label), None)

    # --- Annahmen-Editor --------------------------------------------------------
    st.markdown(_tr("finance_ui.scenarios.assumptions_title", "### Annahmen"))
    sid = int(selected["id"])  # type: ignore[index]
    draft_key_sid = f"fin_scen_draft_{sid}"

    if st.session_state.get(draft_key_sid) is None:
        st.session_state[draft_key_sid] = [dict(e) for e in (selected.get("assumptions") or [])]  # type: ignore[union-attr]
    draft: list[dict] = st.session_state[draft_key_sid]

    if not draft:
        st.caption(_tr("finance_ui.scenarios.assumptions_none", "Keine Annahmen — die Simulation zeigt dann nur die Baseline."))

    for idx, entry in enumerate(draft):
        kind = str(entry.get("kind"))
        params = entry.get("params") if isinstance(entry.get("params"), dict) else {}
        with st.container(border=True):
            row1, row2 = st.columns([8, 1])
            row1.markdown(f"`{kind}` — {_scenario_assumption_label(kind, params)}")
            if row2.button(
                _tr("finance_ui.scenarios.remove_row", "🗑️"),
                key=f"fin_scen_del_{sid}_{idx}",
            ):
                draft.pop(idx)
                st.session_state[draft_key_sid] = draft
                st.rerun()

    # --- Annahmen hinzufügen ----------------------------------------------------
    with st.expander(_tr("finance_ui.scenarios.add_expander", "➕ Annahme hinzufügen"), expanded=False):
        add_kind = st.selectbox(
            _tr("finance_ui.scenarios.kind_label", "Art der Annahme"),
            ["income_delta_pct", "category_monthly_delta_cents", "one_off", "start_balance_override"],
            key="fin_scen_add_kind",
        )

        # Defaults fuer alle Zweige (nur der gewaehlte wird gesetzt) — Typsicherheit.
        pct = 0.0
        cats: list = []
        sel_cat_name = ""
        delta_amount = 0.0
        oo_subkind = "expense"
        oo_amount = 500.0
        oo_date = date.today()
        sb_amount = 0.0

        if add_kind == "income_delta_pct":
            pct = st.number_input(
                _tr("finance_ui.scenarios.income_pct_label", "Einkommensänderung in % (z.B. -20 oder +30)"),
                min_value=-90.0, max_value=500.0, value=0.0, step=1.0, key="fin_scen_add_pct",
            )
        elif add_kind == "category_monthly_delta_cents":
            cats = db.list_categories()
            cat_options = ["— (ohne Kategorie) —"] + [c.name for c in cats] if cats else []
            sel_cat_name = st.selectbox(
                _tr("finance_ui.scenarios.cat_label", "Kategorie (optional)"),
                cat_options or ["—"], key="fin_scen_add_cat",
            )
            delta_amount = st.number_input(
                _tr("finance_ui.scenarios.delta_amount_label", "Monatlicher Delta-Betrag in {currency} (positiv = Ersparnis, negativ = Mehrkosten)", currency=DEFAULT_CURRENCY),
                min_value=-100000.0, max_value=100000.0, value=0.0, step=50.0, key="fin_scen_add_delta",
            )
        elif add_kind == "one_off":
            oo_cols = st.columns([2, 3, 2])
            oo_subkind = oo_cols[0].selectbox(
                _tr("finance_ui.scenarios.oneoff_dir_label", "Richtung"), ["expense", "income"], key="fin_scen_oo_kind"
            )
            oo_amount = oo_cols[1].number_input(
                _tr("finance_ui.scenarios.oneoff_amount_label", "Betrag in {currency} (positiv)", currency=DEFAULT_CURRENCY),
                min_value=0.0, value=500.0, step=50.0, key="fin_scen_oo_amount",
            )
            oo_date = oo_cols[2].date_input(
                _tr("finance_ui.scenarios.oneoff_due_label", "Fällig am"),
                value=date.today(), key="fin_scen_oo_date",
            )
        else:  # start_balance_override
            sb_amount = st.number_input(
                _tr("finance_ui.scenarios.startbal_label", "Startsaldo in {currency} (ersetzt den abgeleiteten Wert)", currency=DEFAULT_CURRENCY),
                min_value=-1000000.0, max_value=10000000.0, value=0.0, step=500.0, key="fin_scen_add_sb",
            )

        add_clicked = st.button(_tr("finance_ui.scenarios.add_button", "➕ Hinzufügen"), key=f"fin_scen_add_btn_{sid}")
        if add_clicked:
            from finance.db_schema import _to_cents

            new_entry: dict | None = None
            error_text: str | None = None
            try:
                if add_kind == "income_delta_pct":
                    if not (-90.0 <= float(pct) <= 500.0):
                        raise ValueError("pct out of range")
                    new_entry = {"kind": "income_delta_pct", "params": {"pct": round(float(pct), 2)}}
                elif add_kind == "category_monthly_delta_cents":
                    cents = _to_cents(delta_amount)
                    if not isinstance(cents, int) or cents == 0:
                        raise ValueError("amount must be non-zero")
                    params_new: dict = {"amount_cents": cents}
                    sel_cat = next((c for c in cats if c.name == sel_cat_name), None) if cats else None
                    if sel_cat is not None and int(sel_cat.id) > 0:
                        params_new["category_id"] = int(sel_cat.id)
                        params_new["category_name"] = str(sel_cat.name)
                    new_entry = {"kind": "category_monthly_delta_cents", "params": params_new}
                elif add_kind == "one_off":
                    cents_oo = _to_cents(oo_amount)
                    if not isinstance(cents_oo, int) or cents_oo <= 0:
                        raise ValueError("amount must be positive")
                    new_entry = {
                        "kind": "one_off",
                        "params": {"kind": str(oo_subkind), "amount_cents": cents_oo, "due_date": oo_date.strftime("%Y-%m-%d")},
                    }
                else:  # start_balance_override
                    new_entry = {
                        "kind": "start_balance_override",
                        "params": {"balance_cents": _to_cents(sb_amount)},
                    }
            except (TypeError, ValueError) as exc:
                error_text = str(exc)

            if new_entry is not None:
                draft.append(new_entry)
                st.session_state[draft_key_sid] = draft
                st.rerun()
            else:
                st.error(_tr("finance_ui.scenarios.add_error", "Annahme ungültig: {error}", error=error_text or "?"))

    # --- Speichern / Löschen ------------------------------------------------------
    act1, act2, _spacer = st.columns([3, 3, 5])
    if act1.button(_tr("finance_ui.scenarios.save_button", "💾 Annahmen speichern"), key=f"fin_scen_save_{sid}"):
        save_res = tools.set_scenario_assumptions({"scenario_id": sid, "assumptions": draft})
        if save_res.get("success"):
            st.success(_tr("finance_ui.scenarios.saved_ok", "Annahmen gespeichert ({count}).", count=len(draft)))
            st.rerun()
        else:
            st.error(_tr("finance_ui.scenarios.save_error", "Speichern fehlgeschlagen: {error}", error=save_res.get("error")))

    if act2.button(
        _tr("finance_ui.scenarios.delete_button", "🗑️ Szenario löschen"), key=f"fin_scen_delete_{sid}"
    ):
        del_res = tools.delete_scenario({"scenario_id": sid})
        if del_res.get("success"):
            st.session_state.pop(draft_key_sid, None)
            st.success(_tr("finance_ui.scenarios.deleted_ok", "Szenario gelöscht."))
            st.rerun()
        else:
            st.error(_tr("finance_ui.scenarios.delete_error", "Löschen fehlgeschlagen: {error}", error=del_res.get("error")))

    # --- Simulation ---------------------------------------------------------------
    st.markdown(_tr("finance_ui.scenarios.sim_title", "### Simulation"))
    sim_cols = st.columns([2, 3])
    horizon = int(sim_cols[0].number_input(
        _tr("finance_ui.scenarios.horizon_label", "Horizont (Monate)"),
        min_value=1, max_value=24, value=6, step=1, key=f"fin_scen_horizon_{sid}",
    ))

    accounts = db.list_accounts() or []
    iban_options: list[tuple[str, str | None]] = [(_tr("finance_ui.scenarios.all_accounts", "Alle Konten"), None)]
    for acct in accounts:
        if getattr(acct, "iban", None):
            label = f"{getattr(acct, 'name', '?')} ({getattr(acct, 'currency', '?')})"
            iban_options.append((label, str(getattr(acct, "iban"))))
    sel_acct_label = sim_cols[1].selectbox(
        _tr("finance_ui.scenarios.account_label", "Konto (bei mehreren Währungen)"),
        [o[0] for o in iban_options], key=f"fin_scen_account_{sid}",
    )
    selected_iban: str | None = next((ib for lab, ib in iban_options if lab == sel_acct_label), None)

    if st.button(_tr("finance_ui.scenarios.simulate_button", "📈 Simulieren"), key=f"fin_scen_sim_{sid}"):
        sim_params: dict[str, object] = {"scenario_id": sid, "forecast_months": horizon}
        if selected_iban is not None:
            sim_params["iban"] = selected_iban
        sim_res = tools.run_scenario_simulation(sim_params)

        if not sim_res.get("success"):
            err_class = str(sim_res.get("error_class") or "")
            st.error(_tr("finance_ui.scenarios.sim_error", "Simulation fehlgeschlagen: {error}", error=sim_res.get("error")))
            if err_class == "multi_currency":
                currencies = ", ".join(str(c) for c in (sim_res.get("currencies") or []))
                st.warning(
                    _tr("finance_ui.scenarios.multi_hint", "Mehrere Währungen gefunden ({cur}) — bitte ein konkretes Konto auswählen.", cur=currencies)
                )
            return

        months_base: list[dict] = sim_res.get("months_base") or []
        months_scen: list[dict] = sim_res.get("months_scenario") or []
        metrics: dict[str, object] = sim_res.get("metrics") or {}

        # Metrik-Karten (nur wenn Saldo-Pfad bekannt)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(_tr("finance_ui.scenarios.m_end_base", "Endsaldo Baseline"), _scenario_metric_value(metrics.get("end_balance_base")))
        m2.metric(_tr("finance_ui.scenarios.m_end_scen", "Endsaldo Szenario"), _scenario_metric_value(metrics.get("end_balance_scenario")))
        delta_cents = metrics.get("delta_cents")
        if isinstance(delta_cents, (int, float)):
            m3.metric(
                _tr("finance_ui.scenarios.m_delta", "Delta"),
                f"{DEFAULT_CURRENCY} {float(delta_cents) / 100.0:+,.2f}",
            )
        else:
            m3.metric(_tr("finance_ui.scenarios.m_delta", "Delta"), "n/a")
        below_zero = metrics.get("months_below_zero")
        if isinstance(below_zero, int):
            m4.metric(
                _tr("finance_ui.scenarios.m_negative_months", "Monate unter 0"),
                str(int(below_zero)),
                delta="⚠️" if below_zero > 0 else None,
            )
        else:
            m4.metric(_tr("finance_ui.scenarios.m_negative_months", "Monate unter 0"), "n/a")

        beyond = metrics.get("one_off_beyond_horizon")
        if isinstance(beyond, int) and beyond > 0:
            st.warning(
                _tr("finance_ui.scenarios.beyond_horizon_warn", "{n} Einmalkosten liegen außerhalb des Horizonts und wurden nicht angewendet.", n=beyond)
            )

        # Chart: Net vs Szenario-Net (+ Saldo-Pfade falls vorhanden)
        import plotly.graph_objects as go  # noqa: PLC0415

        labels = [str(m.get("month", "")) for m in months_scen]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=labels, y=[float(m.get("net", 0.0)) for m in months_scen], name="Net (Baseline)", line=dict(color="#3498db"),
        ))
        fig.add_trace(go.Scatter(
            x=labels, y=[float(m.get("net_scenario", 0.0)) for m in months_scen], name="Net (Szenario)", line=dict(color="#e67e22"),
        ))
        if any("balance" in m for m in months_base) and any("balance_scenario" in m for m in months_scen):
            fig.add_trace(go.Scatter(
                x=labels, y=[float(m.get("balance", 0.0)) for m in months_scen], name=f"Saldo (Baseline)", line=dict(color="#95a5a6", dash="dot"),
            ))
            fig.add_trace(go.Scatter(
                x=labels, y=[float(m.get("balance_scenario", 0.0)) for m in months_scen], name=f"Saldo (Szenario)", line=dict(color="#2ecc71", dash="dash"),
            ))
        fig.update_layout(yaxis_title=DEFAULT_CURRENCY, title=_tr("finance_ui.scenarios.chart_title", "Baseline vs. Szenario"))
        st.plotly_chart(fig, width='stretch')


# ---------------------------------------------------------------------------
# Public entry
# ---------------------------------------------------------------------------


def render_finance_tab() -> None:
    """Rendert den kompletten Finanz-Tab. Wird aus enhanced_streamlit_bot.main() aufgerufen."""
    st.header(_tr("finance_ui.main.header", "💳 Finanzen"))
    st.caption(
        _tr(
            "finance_ui.main.caption",
            "Bank-Kontoauszuege in dedizierter SQLite-DB analysieren. Strikt getrennt von RAG-Wissensbasis und Knowledge-Graph.",
        )
    )
    # Rechtlicher Hinweis (Pflicht fuer oeffentliche Freigabe — siehe
    # docs/19_LICENSES_AND_COMPLIANCE.md): keine Steuer-/Rechts-/Anlageberatung.
    st.info(
        _tr(
            "finance_ui.main.disclaimer",
            "⚠️ This tool provides financial information and analysis only — it is "
            "not tax, legal, or professional investment advice. All data stays on your device.",
        )
    )
    db = FinanceDB.get_instance()
    sub_tabs = st.tabs(
        [
            _tr("finance_ui.tabs.chat", "💬 Chat"),
            _tr("finance_ui.tabs.import", "📥 Import"),
            _tr("finance_ui.tabs.accounts", "🏦 Konten"),
            _tr("finance_ui.tabs.categorization", "🏷️ Kategorisierung"),
            _tr("finance_ui.tabs.budgets", "🎯 Budgets"),
            _tr("finance_ui.tabs.goals", "🎯 Sparziele"),
            _tr("finance_ui.tabs.transfers", "🔁 Transfers"),
            _tr("finance_ui.tabs.analytics", "📊 Auswertungen"),
            _tr("finance_ui.tabs.forecast", "📈 Prognosen"),
            _tr("finance_ui.tabs.scenarios", "📊 Szenarien"),
            _tr("finance_ui.tabs.transactions", "📋 Buchungen"),
        ]
    )
    with sub_tabs[0]:
        _render_chat_tab()
    with sub_tabs[1]:
        _render_import_tab(db)
    with sub_tabs[2]:
        _render_accounts_tab(db)
    with sub_tabs[3]:
        _render_categorization_tab(db)
    with sub_tabs[4]:
        _render_budgets_tab(db)
    with sub_tabs[5]:
        _render_goals_tab(db)
    with sub_tabs[6]:
        _render_transfers_tab(db)
    with sub_tabs[7]:
        _render_analytics_tab(db)
    with sub_tabs[8]:
        _render_forecast_tab(db)
    with sub_tabs[9]:
        _render_scenarios_tab(db)
    with sub_tabs[10]:
        _render_transactions_tab(db)


__all__ = ["render_finance_tab"]
