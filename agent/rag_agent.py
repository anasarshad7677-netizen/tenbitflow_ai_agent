import re
from config import DOCUMENTS_DIR, SALES_CONTACT, SALES_EMAIL
from generation.llm import generate_answer, generate_external_answer
from retrieval.retriever import ProductRetriever

CORE_MODULE_DESCRIPTIONS = {
    "Activity": "Centralized Approvals Centre for task, attendance, leave, idle time, transfer, clearance, and general requests.",
    "Attendance": "Attendance tracking, overtime registers, shift and leave management, daily wage sheets, and 5-stage payroll processing.",
    "Dashboard": "Executive and operational dashboards with real-time KPIs, analytics, and performance overviews.",
    "Management System": "Organizational administration covering company structure, branches, departments, employee records, roles, and permissions.",
    "Productive Timer": "Employee time and activity tracking with company/department filters, bulk enable/disable controls, and idle monitoring.",
    "Project": "Project lifecycle management including client registration, deliverables, milestones, task lists, and team assignments.",
}

MODULE_KEYWORDS = {
    "Activity": ["approval", "approvals", "clearance", "idle approval", "task approval"],
    "Attendance": ["attendance", "payroll", "leave", "overtime", "over time", "punch", "wage", "shift"],
    "Dashboard": ["dashboard", "kpi", "overview", "widget", "analytics"],
    "Management System": ["management system", "role", "permission", "company", "organization", "user management"],
    "Productive Timer": ["productive timer", "timer", "screenshot", "activity tracker", "idle time", "tracking"],
    "Project": ["project", "deliverable", "milestone", "sprint", "board", "task list"],
}

GREETING_RE = re.compile(
    r"^(hi|hello|hey|salam|assalam[\w\s]*|good\s+(morning|afternoon|evening))[!.,\s]*$",
    re.I,
)
LEAVE_POLICY_RE = re.compile(r"\bleave\s+polic(y|ies)\b", re.I)
SALES_ESCALATION_RE = re.compile(
    r"\b(price|pricing|cost|quote|quotation|subscription|plan|billing|discount|final\s+review|sign[\s-]?off|contract)\b",
    re.I,
)
COMPANY_IDENTITY_RE = re.compile(
    r"\b(company\s+name|your\s+company|who\s+are\s+you|what\s+is\s+this\s+(company|platform|software|system)|about\s+tenbitflow)\b",
    re.I,
)
PRODUCT_CATALOG_RE = re.compile(
    r"\b("
    r"(kind|kinds|type|types)\s+of\s+(the\s+|your\s+)?(products?|modules?|systems?|services?)|"
    r"(list|listing|listings|overview|details|summary)\s+(of\s+)?(the\s+|your\s+|all\s+)?(products?|modules?|systems?|solutions?)|"
    r"(what|which|show|tell\s+me\s+about)\s+(are\s+)?(the\s+|your\s+|all\s+)?(products?|modules?|systems?|product\s+suite)|"
    r"systems?\s+you\s+own|"
    r"products?\s+you\s+(have|offer|provide)"
    r")\b",
    re.I,
)


def get_available_modules() -> list[str]:
    modules = []
    if DOCUMENTS_DIR.exists():
        for file_path in sorted(DOCUMENTS_DIR.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in {".md", ".txt", ".pdf"}:
                modules.append(file_path.stem.replace("_", " ").title())
    return ["All Modules"] + modules


def build_product_catalog() -> str:
    modules = [m for m in get_available_modules() if m != "All Modules"]
    lines = [f"**Tenbitflow** offers an integrated suite of **{len(modules)}** core modules:\n"]
    for idx, mod in enumerate(modules, start=1):
        desc = CORE_MODULE_DESCRIPTIONS.get(
            mod,
            f"Dedicated Tenbitflow module for {mod} workflows, records, and operations.",
        )
        lines.append(f"{idx}. **{mod}:** {desc}")
    lines.append("\nAsk about any specific module above to explore its screens, fields, or workflows!")
    return "\n".join(lines)


class TenbitflowAgent:
    def __init__(self, top_k: int = 4, max_distance: float = 1.45):
        self.retriever = ProductRetriever(top_k=top_k)
        self.max_distance = max_distance

    def detect_module(self, query: str) -> str | None:
        q_lower = query.lower()
        scores = {}

        for mod in get_available_modules():
            if mod != "All Modules" and mod.lower() in q_lower:
                scores[mod] = scores.get(mod, 0) + 2

        for module, keywords in MODULE_KEYWORDS.items():
            hits = sum(1 for kw in keywords if kw in q_lower)
            if hits > 0:
                scores[module] = scores.get(module, 0) + hits

        if not scores:
            return None
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        if len(ranked) == 1 or ranked[0][1] > ranked[1][1]:
            return ranked[0][0]
        return None

    def _external_or_sales_handoff(self, query: str, module_label: str) -> dict:
        if not SALES_ESCALATION_RE.search(query):
            ext_answer = generate_external_answer(query)
            if ext_answer:
                return {
                    "answer": ext_answer,
                    "route": "external_api",
                    "module_used": "External API",
                }

        return {
            "answer": (
                f"I don't have information on that (such as pricing, final product reviews, "
                f"or topics outside our documented modules) right here. Please contact our "
                f"sales team at {SALES_EMAIL} or {SALES_CONTACT}, and they'll be glad to help."
            ),
            "route": "sales_handoff",
            "module_used": module_label,
        }

    def run(self, query: str, selected_module: str = "All Modules") -> dict:
        cleaned = query.strip()
        if not cleaned:
            return {
                "answer": "Please enter a question about Tenbitflow modules or workflows.",
                "route": "empty",
                "module_used": selected_module,
            }

        if GREETING_RE.match(cleaned):
            modules = [m for m in get_available_modules() if m != "All Modules"]
            return {
                "answer": (
                    f"Hello! Welcome to **Tenbitflow**. I'm your Tenbitflow Product Assistant—ask me "
                    f"anything about our modules: {', '.join(f'**{m}**' for m in modules)}."
                ),
                "route": "greeting",
                "module_used": "None",
            }

        if COMPANY_IDENTITY_RE.search(cleaned):
            return {
                "answer": (
                    "Our company is **Tenbitflow**. We provide an integrated suite of workforce, "
                    "attendance, payroll, project management, approval, and productivity tracking modules. "
                    "Ask me about any Tenbitflow module or workflow to learn more!"
                ),
                "route": "company_identity",
                "module_used": "Tenbitflow",
            }

        if PRODUCT_CATALOG_RE.search(cleaned):
            return {
                "answer": build_product_catalog(),
                "route": "product_catalog",
                "module_used": "All Modules",
            }

        if LEAVE_POLICY_RE.search(cleaned):
            if selected_module not in ("All Modules", "Attendance"):
                return {
                    "answer": (
                        f"You currently have the **{selected_module}** filter active, while leave "
                        f"management belongs to the **Attendance** module. Please switch the module "
                        f"filter to **Attendance** or select **All Modules** to ask about leave features. "
                        f"Also note that leave policies vary according to each company, as every "
                        f"organization configures its own policy in Tenbitflow."
                    ),
                    "route": "switch_module",
                    "module_used": selected_module,
                }
            return {
                "answer": (
                    "Leave policies vary according to each company, and every organization sets up "
                    "its own custom leave rules and quotas in Tenbitflow. Within the **Attendance** "
                    "module, Tenbitflow provides dedicated screens for managing short and long leaves, "
                    "quota adjustments, and multi-level leave approvals."
                ),
                "route": "policy_guidance",
                "module_used": "Attendance",
            }

        if selected_module and selected_module != "All Modules":
            filtered_chunks = self.retriever.retrieve(cleaned, product=selected_module)
            relevant_filtered = [c for c in filtered_chunks if c["distance"] <= self.max_distance]

            if not relevant_filtered:
                inferred = self.detect_module(cleaned)
                global_chunks = self.retriever.retrieve(cleaned, product=None)
                relevant_global = [c for c in global_chunks if c["distance"] <= self.max_distance]

                target_module = None
                if inferred and inferred != selected_module:
                    target_module = inferred
                elif relevant_global and relevant_global[0]["product"] != selected_module:
                    target_module = relevant_global[0]["product"]

                if target_module:
                    return {
                        "answer": (
                            f"Your question appears to relate to the **{target_module}** module, "
                            f"but you currently have **{selected_module}** selected in the filter. "
                            f"Please remove the filter (select **All Modules**) or switch the filter "
                            f"to **{target_module}** to get the right answer."
                        ),
                        "route": "switch_module",
                        "module_used": selected_module,
                    }

                return self._external_or_sales_handoff(cleaned, selected_module)

            answer = generate_answer(cleaned, relevant_filtered)
            return {
                "answer": answer,
                "route": "manual_filter",
                "module_used": selected_module,
            }

        inferred = self.detect_module(cleaned)
        active_filter = inferred
        route = "auto_routed" if inferred else "global_search"

        chunks = self.retriever.retrieve(cleaned, product=active_filter)

        if active_filter and (not chunks or chunks[0]["distance"] > self.max_distance):
            chunks = self.retriever.retrieve(cleaned, product=None)
            route = "global_fallback"
            active_filter = None

        relevant_chunks = [c for c in chunks if c["distance"] <= self.max_distance]
        if not relevant_chunks:
            return self._external_or_sales_handoff(cleaned, active_filter or "All Modules")

        answer = generate_answer(cleaned, relevant_chunks)
        return {
            "answer": answer,
            "route": route,
            "module_used": active_filter or "All Modules",
        }