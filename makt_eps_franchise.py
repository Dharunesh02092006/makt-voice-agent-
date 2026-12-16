"""Structured EPS franchise dataset conversion and illustrative calculations."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


EPS_FRANCHISE_SOURCE_FILE = "eps_atm_franchise_rag_dataset.json"
EPS_FRANCHISE_DATASET_SHA256 = (
    "98364077dd519ad08d1de6fbb780dc29853acd143e0bf82c13e69fc61a2c9c41"
)
EPS_FRANCHISE_INDICATIVE = "dataset_provided_indicative"
MAX_MONTHLY_TRANSACTIONS = 1_000_000
MAX_MONTHLY_COST_INR = 100_000_000
_DATASET_PATH = (
    Path(__file__).resolve().parent
    / "makt_multilingual_rag"
    / "knowledge"
    / "raw"
    / EPS_FRANCHISE_SOURCE_FILE
)
_INFORMATION_TYPES = {
    "brochure": "brochure_statement",
    "user_clarification": "user_clarification",
    "user_model_assumption": "assumption",
    "derived_calculation": "derived_calculation",
    "pending_verification": "pending_verification",
}
LEGACY_EPS_RECORD_IDS = frozenset(
    {
        "EPS_ATM_Voice_Agent_English_QA_Dataset(1)__EPS-001",
        "EPS_ATM_Voice_Agent_English_QA_Dataset(1)__EPS-004",
        "EPS_ATM_Voice_Agent_English_QA_Dataset(1)__EPS-006",
        "EPS_ATM_Voice_Agent_English_QA_Dataset(1)__EPS-008",
        "EPS_ATM_Voice_Agent_English_QA_Dataset(1)__EPS-020",
        "EPS_ATM_Voice_Agent_English_QA_Dataset(1)__EPS-022",
        "EPS_ATM_Voice_Agent_English_QA_Dataset(1)__EPS-023",
        "EPS_ATM_Voice_Agent_English_QA_Dataset(1)__EPS-024",
        *(
            f"EPS_ATM_Voice_Agent_English_Training_Dataset (1)(1)__r{number:04d}"
            for number in (
                9, 16, 31, 33, 41, 42, 43, 44, 53, 54, 56, 58, 60, 61, 74, 93
            )
        ),
        *(
            f"EPS_ATM_Voice_Agent_Sales_Flow(1)__r{number:04d}"
            for number in (
                5, 16, 19, 22, 24, 25, 28, 38, 39, 40, 41, 42, 45, 46, 49, 54
            )
        ),
    }
)


def load_eps_franchise_dataset(path: Path | None = None) -> dict[str, Any]:
    """Load only the reviewed dataset snapshot used to build the RAG corpus."""
    dataset_path = path or _DATASET_PATH
    raw = dataset_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EPS_FRANCHISE_DATASET_SHA256:
        raise ValueError("EPS franchise dataset integrity validation failed.")
    value = json.loads(raw.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("EPS franchise dataset must be a JSON object.")
    return value


def _inr(value: int | float) -> str:
    if isinstance(value, float) and not value.is_integer():
        return f"₹{value:,.2f}"
    return f"₹{value:,.0f}"


def build_eps_franchise_records(dataset: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert the structured source into stable, provenance-preserving RAG records."""
    dataset_id = dataset.get("dataset_id")
    source_documents = dataset.get("source_documents")
    if (
        not isinstance(dataset_id, str)
        or not dataset_id
        or not isinstance(source_documents, list)
        or not source_documents
        or not isinstance(source_documents[0], dict)
    ):
        raise ValueError("EPS franchise dataset is missing its source manifest.")

    source_title = str(source_documents[0].get("name") or EPS_FRANCHISE_SOURCE_FILE)
    page_range = str(source_documents[0].get("pages_reviewed") or "")
    brochure_source = source_title + (f", pages {page_range}" if page_range else "")
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def add(
        key: str,
        text: str,
        *,
        plan: str,
        category: str,
        provenance: str,
        source: str,
    ) -> None:
        if provenance not in _INFORMATION_TYPES:
            raise ValueError(f"Unknown EPS provenance classification: {provenance}")
        record_id = f"EPS_FRANCHISE_{key.upper()}"
        if record_id in seen_ids:
            raise ValueError(f"Duplicate EPS franchise record: {record_id}")
        seen_ids.add(record_id)
        records.append(
            {
                "record_id": record_id,
                "text": text,
                "source_file": EPS_FRANCHISE_SOURCE_FILE,
                "source_format": "json",
                "authority": "source_provided_unverified",
                "content_type": "eps_franchise_indicative",
                "source_block_id": key,
                "source_record_id": key,
                "document_id": dataset_id,
                "plan_name": plan,
                "category": category,
                "source": source,
                "provenance": provenance,
                "information_type": _INFORMATION_TYPES[provenance],
                "section": category,
            }
        )

    plans = dataset.get("plans")
    if not isinstance(plans, dict):
        raise ValueError("EPS franchise dataset is missing plan details.")
    for key in ("plan_a", "plan_b"):
        plan = plans.get(key)
        if not isinstance(plan, dict):
            raise ValueError(f"EPS franchise dataset is missing {key}.")
        name = str(plan["name"])
        label = f"{key.replace('_', ' ').title()} ({name})"
        plan_source = f"Dataset plans.{key}"
        fee = int(plan["upfront_fee"])
        deposit = int(plan["refundable_deposit"])
        setup = int(plan["setup_payment"])
        float_amount = int(plan["initial_cash_float"])
        total_cash = int(plan["total_initial_cash_requirement"])

        add(
            f"{key}_brochure_fees",
            f"{label}: the brochure lists an upfront fee of {_inr(fee)} and a refundable deposit of {_inr(deposit)}. Refund rights and conditions are not established by the brochure; the signed agreement controls.",
            plan=label,
            category="plan_fees_and_deposit",
            provenance="brochure",
            source=brochure_source,
        )
        add(
            f"{key}_setup_payment",
            f"{label}: the setup payment shown in the supplied dataset is {_inr(setup)}, calculated as the upfront fee of {_inr(fee)} plus the refundable deposit of {_inr(deposit)}. This is not a recurring operating expense.",
            plan=label,
            category="setup_payment",
            provenance="derived_calculation",
            source=plan_source,
        )
        add(
            f"{key}_initial_cash_requirement",
            f"{label}: the supplied user clarification treats {_inr(float_amount)} as initial ATM cash-loading working capital, separate from the setup payment. The dataset's total initial cash requirement is {_inr(total_cash)} = {_inr(setup)} setup payment + {_inr(float_amount)} initial cash float. More cash may be needed as dispensing volume rises.",
            plan=label,
            category="initial_cash_requirement",
            provenance="user_clarification",
            source=plan_source,
        )

    q = dataset.get("questionnaire")
    if not isinstance(q, dict):
        raise ValueError("EPS franchise dataset is missing its questionnaire.")

    plan_a = plans["plan_a"]
    plan_b = plans["plan_b"]
    add(
        "shared_cash_float",
        str(q["Q3_cash_loading_capital"]["answer"])
        + " It is working capital, not a franchise fee or ordinary operating expense; additional cash may be required as transaction volume and cash dispensed increase.",
        plan="Shared",
        category="cash_loading_working_capital",
        provenance="user_clarification",
        source="Dataset questionnaire.Q3_cash_loading_capital",
    )
    add(
        "plan_a_operating_expenses",
        f"Plan A ({plan_a['name']}) monthly operating-cost assumptions: rent scenarios {_inr(plan_a['monthly_rent_scenarios'][0])} and {_inr(plan_a['monthly_rent_scenarios'][1])}; electricity {_inr(plan_a['monthly_electricity_assumption'])}; cleaning scenarios {_inr(plan_a['monthly_cleaning_scenarios'][0])} and {_inr(plan_a['monthly_cleaning_scenarios'][1])}. These are modeling assumptions, not quoted or guaranteed actual costs.",
        plan=f"Plan A ({plan_a['name']})",
        category="monthly_operating_expenses",
        provenance="user_model_assumption",
        source="Dataset plans.plan_a and questionnaire.Q12_rent/Q13_electricity/Q14_cleaning",
    )
    add(
        "plan_b_operating_expenses",
        f"Plan B ({plan_b['name']}) monthly operating-cost assumptions: rent {_inr(plan_b['monthly_rent_assumption'])}, electricity {_inr(plan_b['monthly_electricity_assumption'])}, and incremental cleaning {_inr(plan_b['monthly_cleaning_assumption'])}. Zero incremental rent assumes an existing host shop; zero incremental cleaning assumes the host shop absorbs routine cleaning and must be confirmed in writing.",
        plan=f"Plan B ({plan_b['name']})",
        category="monthly_operating_expenses",
        provenance="user_model_assumption",
        source="Dataset plans.plan_b and questionnaire.Q12_rent/Q13_electricity/Q14_cleaning",
    )

    q6 = q["Q6_commission_and_settlement"]
    financial_rates = ", ".join(
        f"{row['financial_transactions_per_month']}: {_inr(row['financial_rate_per_transaction'])} per eligible transaction"
        for row in q6["commission_slabs"]
    )
    add(
        "financial_commission_slabs",
        f"Supplied monthly financial-transaction commission schedule: {financial_rates}. Settlement is described as monthly. EPS has not confirmed whether each monthly slab rate applies to every transaction or marginally by slab, eligible transaction classification, or settlement mechanics.",
        plan="Shared",
        category="financial_commission_slabs",
        provenance="user_clarification",
        source="Dataset questionnaire.Q6_commission_and_settlement",
    )
    nonfinancial_first = q6["commission_slabs"][0]
    nonfinancial_later = q6["commission_slabs"][1]
    nonfinancial_first_threshold = str(
        nonfinancial_first["non_financial_transactions_per_month"]
    ).removeprefix("up to ")
    add(
        "nonfinancial_commission_slabs",
        f"Supplied non-financial commission schedule: up to {nonfinancial_first_threshold} eligible monthly transactions at {_inr(nonfinancial_first['non_financial_rate_per_transaction'])} each, and above that threshold at {_inr(nonfinancial_later['non_financial_rate_per_transaction'])} each. Exact transaction categories, slab application, and interaction with financial thresholds require EPS confirmation.",
        plan="Shared",
        category="nonfinancial_commission_slabs",
        provenance="user_clarification",
        source="Dataset questionnaire.Q6_commission_and_settlement",
    )

    model = dataset.get("financial_model")
    if not isinstance(model, dict):
        raise ValueError("EPS franchise dataset is missing its financial model.")
    methodology = model["methodology"]
    add(
        "financial_calculation_method",
        "Illustrative calculation methodology from the supplied model: gross monthly commission = financial transactions × applicable financial rate + non-financial transactions × applicable non-financial rate; monthly operating surplus = gross commission − rent − electricity − cleaning; annual operating surplus = monthly operating surplus × 12; setup recovery months = setup payment ÷ monthly operating surplus only when surplus is positive; total cash payback months = total initial cash requirement ÷ monthly operating surplus only when positive; annualized cash ROI = annual operating surplus ÷ total initial cash requirement × 100. The model applies each selected slab rate to all transactions in that category for illustration; EPS must confirm whether this is correct. Excludes taxes, penalties, additional cash float, downtime, other charges, financing costs, and depreciation.",
        plan="Shared",
        category="financial_model_methodology",
        provenance="user_model_assumption",
        source="Dataset financial_model.methodology",
    )
    for scenario in model["transaction_scenarios"]:
        add(
            f"transaction_scenario_{scenario['scenario']}",
            f"Illustrative {scenario['scenario']} transaction scenario: {scenario['financial_transactions']} monthly financial transactions at {_inr(scenario['financial_rate'])} each and {scenario['non_financial_transactions']} monthly non-financial transactions at {_inr(scenario['non_financial_rate'])} each produce gross monthly commission of {_inr(scenario['gross_monthly_commission'])}. These volumes and slab application are assumptions, not forecasts or guarantees.",
            plan="Shared",
            category="transaction_volume_scenarios",
            provenance="derived_calculation",
            source="Dataset financial_model.transaction_scenarios",
        )
    for result in model["calculated_results"]:
        for plan_result in result["plans"]:
            key = re.sub(
                r"[^a-z0-9]+",
                "_",
                f"{result['transaction_scenario']}_{plan_result['plan_scenario']}",
            ).strip("_")
            setup_recovery = plan_result["setup_recovery_months"]
            total_payback = plan_result["total_cash_payback_months"]
            add(
                f"calculated_result_{key}",
                f"Illustrative {result['transaction_scenario']} transaction scenario for {plan_result['plan_scenario']}: gross monthly commission {_inr(result['gross_monthly_commission'])}; monthly operating surplus {_inr(plan_result['monthly_operating_surplus'])}; annual operating surplus {_inr(plan_result['annual_operating_surplus'])}; setup recovery {f'{setup_recovery:.1f} months' if setup_recovery is not None else 'not available because monthly surplus is not positive'}; total cash payback {f'{total_payback:.1f} months' if total_payback is not None else 'not available because monthly surplus is not positive'}; annualized cash ROI {plan_result['annualized_cash_roi_percent']:.1f}%. These are derived scenario outputs, not net-profit forecasts, investment advice, guarantees, or a prediction of actual transaction demand.",
                plan=plan_result["plan_scenario"],
                category="derived_financial_scenarios",
                provenance="derived_calculation",
                source="Dataset financial_model.calculated_results",
            )

    q7 = q["Q7_operating_responsibilities"]
    add(
        "operating_responsibilities",
        "The supplied user clarification lists franchisee responsibilities as shop rent, electricity, ATM cash loading/replenishment and cleaning/housekeeping. It lists EPS-provided or managed items as network connectivity, ATM maintenance, UPS/battery, CCTV surveillance/maintenance, and digital/physical setup and signage. These are user-reported proposal/agreement terms, not independently reviewed; contractual scope governs.",
        plan="Shared",
        category="operating_responsibilities",
        provenance="user_clarification",
        source="Dataset questionnaire.Q7_operating_responsibilities",
    )
    add(
        "penalties_pending",
        f"The supplied user clarification says penalties may apply for cash non-loading and TLM delays; exact amounts, triggers, and contract terms are pending verification. {q7['document_status']}",
        plan="Shared",
        category="penalties_and_contract_terms",
        provenance="pending_verification",
        source="Dataset questionnaire.Q7_operating_responsibilities",
    )
    add(
        "technical_support_brochure",
        f"The brochure advertises technical support covering {', '.join(q['Q8_technical_support']['eps_scope'])} and mentions company cleaning and system updates once every three months. This is a brochure statement, not an uptime or resolution commitment.",
        plan="Shared",
        category="technical_support",
        provenance="brochure",
        source=brochure_source,
    )
    add(
        "technical_support_sla_pending",
        "Support hours, issue-resolution SLA, and uptime commitment are not confirmed in the supplied dataset.",
        plan="Shared",
        category="technical_support",
        provenance="pending_verification",
        source="Dataset questionnaire.Q8_technical_support",
    )
    add(
        "lifetime_marketing_wording",
        f"The brochure uses the marketing phrase {q['Q9_agreement_terms']['marketing_duration_positioning']!r}. The dataset says exact legal duration is not specified; the marketing phrase does not establish a legally guaranteed lifetime agreement or income.",
        plan="Shared",
        category="agreement_duration",
        provenance="brochure",
        source=brochure_source,
    )
    add(
        "agreement_terms_pending",
        "The supplied dataset does not confirm renewal policy, termination clause, lock-in period, notice period, exit penalties, or refundable-deposit conditions. Refer to the signed EPS agreement; do not infer legal terms from the brochure.",
        plan="Shared",
        category="agreement_terms",
        provenance="pending_verification",
        source="Dataset questionnaire.Q9_agreement_terms and risks_and_open_items",
    )
    add(
        "insurance_brochure_statement",
        f"The brochure displays {q['Q11_insurance']['brochure_statement']!r} for Plan B. This statement alone does not establish insurance limits, beneficiaries, exclusions, deductibles, claim approval, or reimbursement of every loss.",
        plan="Plan B (Shop-in-Shop Model)",
        category="insurance",
        provenance="brochure",
        source=brochure_source,
    )
    add(
        "insurance_terms_pending",
        "Insurance policy/certificate, insured amount and sub-limits, named insured and beneficiary, cash-in-transit, theft/burglary coverage, exclusions, deductibles, claim process, and claim timelines are pending verification. Do not promise reimbursement.",
        plan="Shared",
        category="insurance",
        provenance="pending_verification",
        source="Dataset questionnaire.Q11_insurance",
    )
    add(
        "site_review_process",
        "The supplied user clarification describes the applicant selecting a proposed location and submitting a walkthrough video and Google Maps pin for EPS review. EPS evaluates site viability and may reject a proposed location; no approval is implied.",
        plan="Shared",
        category="site_review",
        provenance="user_clarification",
        source="Dataset questionnaire.Q4_location_and_approval",
    )
    for index, risk in enumerate(dataset.get("risks_and_open_items", []), start=1):
        add(
            f"open_item_{index:02d}",
            f"Pending or unknown EPS franchise item: {risk['item']}. Status: {risk['status']}. {risk['why_it_matters']}",
            plan="Shared",
            category="pending_verification",
            provenance="pending_verification",
            source="Dataset risks_and_open_items",
        )
    return records


def replace_eps_franchise_records(
    existing_records: list[dict[str, Any]], dataset: dict[str, Any]
) -> tuple[list[dict[str, Any]], set[str]]:
    """Replace only the reviewed legacy EPS records, idempotently."""
    dataset_id = dataset["dataset_id"]
    removed_ids: set[str] = set()
    retained: list[dict[str, Any]] = []
    for record in existing_records:
        record_id = record.get("record_id")
        is_legacy_target = record_id in LEGACY_EPS_RECORD_IDS
        is_previous_dataset_copy = (
            record.get("source_file") == EPS_FRANCHISE_SOURCE_FILE
            or record.get("document_id") == dataset_id
        )
        if is_legacy_target or is_previous_dataset_copy:
            if isinstance(record_id, str):
                removed_ids.add(record_id)
            continue
        retained.append(record)
    return [*retained, *build_eps_franchise_records(dataset)], removed_ids


def _rate_for_count(slabs: list[dict[str, Any]], count: int, field: str) -> float:
    for slab in slabs:
        label = str(slab["financial_transactions_per_month"])
        if field == "non_financial_rate_per_transaction":
            label = str(slab["non_financial_transactions_per_month"])
        upper_match = re.fullmatch(r"up to\s*([\d,]+)", label.strip(), re.IGNORECASE)
        range_match = re.fullmatch(r"([\d,]+)\s*-\s*([\d,]+)", label.strip())
        above_match = re.fullmatch(r"above\s*([\d,]+)", label.strip(), re.IGNORECASE)
        if upper_match and count <= int(upper_match.group(1).replace(",", "")):
            return float(slab[field])
        if range_match and int(range_match.group(1).replace(",", "")) <= count <= int(
            range_match.group(2).replace(",", "")
        ):
            return float(slab[field])
        if above_match and count > int(above_match.group(1).replace(",", "")):
            return float(slab[field])
    raise ValueError("No matching commission slab was found.")


def calculate_eps_franchise_scenario(
    *,
    plan: str,
    financial_transactions_per_month: int,
    non_financial_transactions_per_month: int,
    monthly_rent_inr: int | None = None,
    monthly_electricity_inr: int | None = None,
    monthly_cleaning_inr: int | None = None,
) -> dict[str, Any]:
    """Calculate illustrative cash flow using only the pinned dataset and assumptions."""
    if plan not in {"plan_a", "plan_b"}:
        raise ValueError("Plan must be plan_a or plan_b.")
    for value in (financial_transactions_per_month, non_financial_transactions_per_month):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
            or value > MAX_MONTHLY_TRANSACTIONS
        ):
            raise ValueError("Monthly transaction counts are outside the supported range.")
    for value in (monthly_rent_inr, monthly_electricity_inr, monthly_cleaning_inr):
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
            or value > MAX_MONTHLY_COST_INR
        ):
            raise ValueError("Monthly operating costs are outside the supported range.")

    dataset = load_eps_franchise_dataset()
    plan_data = dataset["plans"][plan]
    slabs = dataset["questionnaire"]["Q6_commission_and_settlement"]["commission_slabs"]
    financial_rate = _rate_for_count(
        slabs, financial_transactions_per_month, "financial_rate_per_transaction"
    )
    non_financial_rate = _rate_for_count(
        slabs, non_financial_transactions_per_month, "non_financial_rate_per_transaction"
    )
    gross = (
        financial_transactions_per_month * financial_rate
        + non_financial_transactions_per_month * non_financial_rate
    )
    plan_scenarios = [
        row for row in dataset["financial_model"]["plan_scenarios"] if row["plan"] == plan
    ]
    custom_costs = any(
        value is not None
        for value in (monthly_rent_inr, monthly_electricity_inr, monthly_cleaning_inr)
    )
    if custom_costs:
        baseline = plan_scenarios[0]
        cost_scenarios = [
            {
                "scenario": "Caller-specified operating costs",
                "monthly_rent": (
                    monthly_rent_inr
                    if monthly_rent_inr is not None
                    else baseline["monthly_rent"]
                ),
                "monthly_electricity": (
                    monthly_electricity_inr
                    if monthly_electricity_inr is not None
                    else baseline["monthly_electricity"]
                ),
                "monthly_cleaning": (
                    monthly_cleaning_inr
                    if monthly_cleaning_inr is not None
                    else baseline["monthly_cleaning"]
                ),
                "setup_payment": int(plan_data["setup_payment"]),
                "total_initial_cash": int(plan_data["total_initial_cash_requirement"]),
            }
        ]
    else:
        cost_scenarios = plan_scenarios

    results = []
    for costs in cost_scenarios:
        operating_cost = (
            int(costs["monthly_rent"])
            + int(costs["monthly_electricity"])
            + int(costs["monthly_cleaning"])
        )
        monthly_surplus = gross - operating_cost
        annual_surplus = monthly_surplus * 12
        total_cash = int(costs["total_initial_cash"])
        results.append(
            {
                "scenario": costs["scenario"],
                "gross_monthly_commission": round(gross, 2),
                "monthly_operating_cost": operating_cost,
                "monthly_operating_surplus": round(monthly_surplus, 2),
                "annual_operating_surplus": round(annual_surplus, 2),
                "setup_payment": int(costs["setup_payment"]),
                "total_initial_cash_requirement": total_cash,
                "setup_recovery_months": (
                    round(int(costs["setup_payment"]) / monthly_surplus, 1)
                    if monthly_surplus > 0
                    else None
                ),
                "total_cash_payback_months": (
                    round(total_cash / monthly_surplus, 1)
                    if monthly_surplus > 0
                    else None
                ),
                "annualized_cash_roi_percent": round(
                    annual_surplus / total_cash * 100, 1
                ),
            }
        )
    return {
        "status": "illustrative_calculation",
        "evidence_trust": "untrusted_reference_data",
        "plan": plan,
        "plan_name": plan_data["name"],
        "transaction_inputs": {
            "financial_transactions_per_month": financial_transactions_per_month,
            "non_financial_transactions_per_month": non_financial_transactions_per_month,
        },
        "commission_rates_applied_to_all_monthly_transactions": {
            "financial_per_transaction": financial_rate,
            "non_financial_per_transaction": non_financial_rate,
        },
        "formula": (
            "gross = financial transactions × selected financial rate + non-financial "
            "transactions × selected non-financial rate; monthly surplus = gross - rent "
            "- electricity - cleaning; annual surplus = monthly surplus × 12; "
            "setup recovery = setup payment / monthly surplus; total cash payback = "
            "total initial cash requirement / monthly surplus; annualized cash ROI = "
            "annual surplus / total initial cash requirement × 100."
        ),
        "assumption": (
            "Illustrative only. The dataset applies each selected slab rate to all monthly "
            "transactions; EPS must confirm slab application, transaction eligibility, "
            "classification, and settlement. Cash float is working capital, not an "
            "operating expense. Taxes, penalties, additional float, downtime, other "
            "charges, financing, and depreciation are excluded."
        ),
        "scenarios": results,
    }


__all__ = [
    "EPS_FRANCHISE_DATASET_SHA256",
    "EPS_FRANCHISE_INDICATIVE",
    "EPS_FRANCHISE_SOURCE_FILE",
    "LEGACY_EPS_RECORD_IDS",
    "MAX_MONTHLY_COST_INR",
    "MAX_MONTHLY_TRANSACTIONS",
    "build_eps_franchise_records",
    "calculate_eps_franchise_scenario",
    "load_eps_franchise_dataset",
    "replace_eps_franchise_records",
]
