#!/usr/bin/env python3
"""
Enhanced Streamlit app for the Multi-Agent Versailles Assistant
"""

import streamlit as st
import sys
from pathlib import Path
from dotenv import load_dotenv
import json
from datetime import date

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from versailles_agent.rag.agentic_rag import AgenticRAGSystem
from versailles_agent.agents.manager_agent import ManagerAgent
from versailles_agent.agents.specialized_agents import (
    TicketsAgent,
    ExpositionsAgent,
    GuidedVisitsAgent,
    SpecialEventsAgent,
    WeatherAgent,
    LunchAccommodationAgent
)
from langchain_mistralai import ChatMistralAI

# Load environment
load_dotenv()


def _safe_rerun():
    """Compatibility helper to rerun across Streamlit versions."""
    try:
        if hasattr(st, "rerun") and callable(st.rerun):
            st.rerun()
            return
    except Exception:
        pass
    # Fallback: stop current run; UI will re-render next interaction
    st.stop()


def _serialize_sources(sources):
    """Convert heterogeneous source objects to JSON-serializable dicts.

    Supports LangChain Documents and plain dicts. Unknown types become strings.
    """
    serialized = []
    if not sources:
        return serialized
    for src in sources:
        try:
            # Handle dict-like first
            if isinstance(src, dict):
                url = src.get("url") or src.get("metadata", {}).get("url")
                serialized.append({
                    "url": url or "No URL",
                    "page_content": src.get("page_content", ""),
                    "metadata": src.get("metadata", {}),
                })
                continue

            # Handle objects with attributes like LangChain Document
            if hasattr(src, "page_content") or hasattr(src, "metadata"):
                metadata = getattr(src, "metadata", {}) or {}
                url = metadata.get("url")
                serialized.append({
                    "url": url or "No URL",
                    "page_content": getattr(src, "page_content", ""),
                    "metadata": metadata,
                })
                continue

            # Fallback to string representation
            serialized.append({
                "url": "No URL",
                "page_content": str(src),
                "metadata": {},
            })
        except Exception:
            serialized.append({
                "url": "No URL",
                "page_content": "[unserializable source]",
                "metadata": {},
            })
    return serialized


def _load_ticket_catalog():
    """Load structured ticket catalog from data/billet.json if available."""
    candidates = [
        Path("data") / "billet.json",
        Path.cwd() / "data" / "billet.json",
    ]
    for p in candidates:
        try:
            if p.exists():
                with p.open("r", encoding="utf-8") as f:
                    return json.load(f)
        except Exception:
            continue
    # Fallback: synthesize a minimal catalog from versailles_billets_entrees_v2.json
    try:
        ve_path = Path("data") / "versailles_billets_entrees_v2.json"
        if ve_path.exists():
            with ve_path.open("r", encoding="utf-8") as f:
                raw = json.load(f)
            items = raw.get("items", [])
            billets = []
            for it in items:
                billets.append({
                    "name": it.get("nom_billet", ""),
                    "conditions": {"free": it.get("conditions_gratuite", "")},
                    "price": it.get("tarif_plein", ""),
                })
            return {"Billets d'entrée": billets}
    except Exception:
        pass
    return {}


@st.cache_resource
def _load_all_catalogs():
    """Load and cache all local JSON catalogs required for planning.

    Returns a dict with keys: billets_entrees, visites_guidees, visites_famille, activites_18_25
    Each value is a dict with metadata and items list.
    """
    base = Path("data")
    def _safe_json(path: Path):
        try:
            if path.exists():
                with path.open("r", encoding="utf-8") as f:
                    return json.load(f)
        except Exception:
            return None
        return None

    return {
        "billets_entrees": _safe_json(base / "versailles_billets_entrees_v2.json") or {"items": []},
        "visites_guidees": _safe_json(base / "versailles_visites_guidees_v2.json") or {"items": []},
        "visites_famille": _safe_json(base / "versailles_visites_famille_v2.json") or {"items": []},
        "activites_18_25": _safe_json(base / "versailles_activites_18_25_v2.json") or {"items": []},
    }


def _infer_prefs_from_text(free_text: str):
    """Enhanced keyword extraction from user's free text to infer preferences.

    Returns a dict: { wants_domain: bool, wants_chateau: bool, likes: set[str],
                     num_visitors: int|None, visitor_details: list, eu_mentioned: bool }
    """
    txt = (free_text or "").lower()
    likes = set()
    wants_domain = any(k in txt for k in ["tout", "ensemble", "domaine", "trianon", "jardins"]) and ("château uniquement" not in txt)
    wants_chateau = ("château" in txt) and not wants_domain

    # Try to extract visitor count
    num_visitors = None
    import re

    # First, try to detect "X adultes et Y enfants" patterns and sum them
    adult_child_patterns = [
        r"(\d+)\s*adultes?\s*et\s*(\d+)\s*enfants?",
        r"(\d+)\s*adultes?\s*\+\s*(\d+)\s*enfants?",
        r"(\d+)\s*adultes?\s*,\s*(\d+)\s*enfants?",
        r"(\d+)\s*adultes?\s*avec\s*(\d+)\s*enfants?",
        r"(\d+)\s*adultes?\s*[\+\&]\s*(\d+)\s*enfants?"
    ]

    for pattern in adult_child_patterns:
        match = re.search(pattern, txt, re.IGNORECASE)
        if match:
            try:
                adults = int(match.group(1))
                children = int(match.group(2))
                num_visitors = adults + children
                break
            except (ValueError, IndexError):
                continue

    # If no adult+child pattern found, try simpler patterns
    if num_visitors is None:
        simple_patterns = [
            r"nous sommes (\d+)",
            r"(\d+) personnes?",
            r"famille de (\d+)",
            r"groupe de (\d+)",
            r"(\d+) adultes?",
            r"à (\d+)",
            r"pour (\d+)"
        ]
        for pattern in simple_patterns:
            match = re.search(pattern, txt, re.IGNORECASE)
            if match:
                try:
                    num_visitors = int(match.group(1))
                    break
                except (ValueError, IndexError):
                    continue

    # Extract specific ages mentioned in text
    age_mentions = []
    age_patterns = [
        r"(\d+)\s*ans?",
        r"age[é]?s?\s+de\s+(\d+)",
        r"(\d+)\s*year",
        r"de\s+(\d+)\s*ans?"
    ]

    for pattern in age_patterns:
        matches = re.finditer(pattern, txt, re.IGNORECASE)
        for match in matches:
            try:
                age = int(match.group(1))
                if 0 <= age <= 120:  # Reasonable age range
                    age_mentions.append(age)
            except (ValueError, IndexError):
                continue

    # Remove duplicates and sort
    age_mentions = sorted(list(set(age_mentions)))

    # Detect EU residence mentions
    eu_mentioned = any(keyword in txt for keyword in [
        "ue", "u.e", "union européenne", "union europeenne", "européen", "europeen",
        "français", "francais", "france", "belge", "belgique", "allemand", "allemagne",
        "italien", "italie", "espagnol", "espagne", "portugal", "portugais",
        "européenne", "europeenne", "citoyen européen", "citoyen europeen",
        "résident européen", "resident europeen", "europe", "européens", "europeens"
    ])

    # Build visitor details based on detected info
    visitor_details = []
    adults_from_pattern = 0
    children_from_pattern = 0

    # Extract adult/child count from the pattern match if available
    for pattern in adult_child_patterns:
        match = re.search(pattern, txt, re.IGNORECASE)
        if match:
            try:
                adults_from_pattern = int(match.group(1))
                children_from_pattern = int(match.group(2))
                break
            except (ValueError, IndexError):
                continue

    if num_visitors and (age_mentions or adults_from_pattern > 0):

        # Separate adults and children from detected ages
        adult_ages = [age for age in age_mentions if age >= 18]
        child_ages = [age for age in age_mentions if age < 18]

        # Create visitor details matching the adult/child structure
        visitor_idx = 0
        adult_counter = 1
        child_counter = 1

        # Add adults first (with detected ages if available)
        adults_to_create = adults_from_pattern if adults_from_pattern > 0 else max(1, len(adult_ages))
        for _ in range(adults_to_create):
            if visitor_idx < num_visitors:
                age = adult_ages.pop(0) if adult_ages else 30
                visitor_details.append({
                    "label": f"Adulte {adult_counter}",
                    "age": age,
                    "eu_resident": eu_mentioned
                })
                adult_counter += 1
                visitor_idx += 1

        # Add children (with detected ages if available)
        children_to_create = children_from_pattern if children_from_pattern > 0 else len(child_ages)
        for _ in range(children_to_create):
            if visitor_idx < num_visitors:
                age = child_ages.pop(0) if child_ages else 10
                visitor_details.append({
                    "label": f"Enfant {child_counter}",
                    "age": age,
                    "eu_resident": eu_mentioned
                })
                child_counter += 1
                visitor_idx += 1

        # Fill any remaining slots with defaults
        while visitor_idx < num_visitors:
            visitor_details.append({
                "label": f"Visiteur {visitor_idx + 1}",
                "age": 30,
                "eu_resident": eu_mentioned
            })
            visitor_idx += 1

    mapping = {
        "vr": ["vr", "réalité virtuelle", "realite virtuelle"],
        "barque": ["barque", "bateau", "grand canal"],
        "vélo": ["vélo", "velo", "bike"],
        "spectacle": ["spectacle", "concert", "jardins musicaux", "grandes eaux"],
        "famille": ["famille", "enfants", "kids", "bébé", "bebe"],
        "guidée": ["guidée", "guide", "tour"],
        "18-25": ["18-25", "18 25", "jeune", "etudiant", "étudiant"],
    }
    for key, kws in mapping.items():
        if any(k in txt for k in kws):
            likes.add(key)
    return {
        "wants_domain": wants_domain,
        "wants_chateau": wants_chateau,
        "likes": likes,
        "num_visitors": num_visitors,
        "visitor_details": visitor_details,
        "age_mentions": age_mentions,
        "eu_mentioned": eu_mentioned,
    }


def _sort_tickets_by_priority(tickets):
    """Sort tickets with Passeport first, Château last, others in between"""
    def ticket_priority(item):
        name = (item.get("nom_billet") or "").lower()

        # Highest priority: Passeport (basic)
        if name == "passeport":
            return 0

        # High priority: Trianon-related tickets
        if "trianon" in name and "passeport" not in name:
            return 1

        # Medium-high priority: VR and experience packages
        if any(exp in name for exp in ["vr", "réalité virtuelle", "realite virtuelle"]):
            return 2

        # Medium priority: Spectacle tickets
        if any(spec in name for spec in ["grandes eaux", "jardins musicaux", "spectacle"]):
            return 3

        # Low priority: Other packages
        if any(pkg in name for pkg in ["tea time", "+", "&"]):
            return 4

        # Lowest priority: Basic Château ticket
        if "château" in name or "chateau" in name:
            return 5

        # Default: medium priority
        return 2.5

    return sorted(tickets, key=ticket_priority)


def _recommend_from_catalogs(planner, catalogs):
    """Build recommendations from all four catalogs based on planner state and inferred prefs.

    Returns a dict with keys: tickets, guided, family, young18_25
    """
    wants_full_domain = planner.get("visit_scope") == "domaine"
    visitors = planner.get("visitors", [])
    ages = [v.get("age", 0) or 0 for v in visitors]
    min_age = min(ages) if ages else None
    max_age = max(ages) if ages else None
    likes = set(planner.get("inferred_likes", []))

    # Tickets: select relevant from billets_entrees
    tickets_src = catalogs.get("billets_entrees", {}).get("items", [])
    tickets = []
    for item in tickets_src:
        name = (item.get("nom_billet") or "").lower()
        if wants_full_domain and ("passeport" in name or "domaine de trianon" in name or "réalité virtuelle" in name or "realite virtuelle" in name):
            tickets.append(item)
        elif not wants_full_domain and ("château" in name or "chateau" in name):
            tickets.append(item)
        elif "grandes eaux" in name or "jardins musicaux" in name:
            if "spectacle" in likes:
                tickets.append(item)

    # Sort tickets by priority (Passeport first, Château last)
    tickets = _sort_tickets_by_priority(tickets)

    # Guided visits
    guided_src = catalogs.get("visites_guidees", {}).get("items", [])
    guided = []
    for item in guided_src:
        t = (item.get("type_billet") or "").lower()
        name = (item.get("nom_billet") or "").lower()
        if "visite_guidée" in t or "visite_guid" in t:
            if "guidée" in likes or "guidé" in likes or "guide" in likes or "guidée" in planner.get("activities", []):
                guided.append(item)
            else:
                # Include a small subset of iconic themes
                if any(k in name for k in ["marie-antoinette", "appartements privés", "petit trianon", "lieux cachés", "louis-philippe"]):
                    guided.append(item)

    # Family visits
    family_src = catalogs.get("visites_famille", {}).get("items", [])
    family = []
    for item in family_src:
        a_min = item.get("age_mini")
        a_max = item.get("age_maxi")
        if min_age is not None:
            if a_min is not None and min_age < a_min:
                continue
        if max_age is not None and a_max is not None and max_age > a_max:
            continue
        if "famille" in (item.get("type_billet") or "") or "contée" in (item.get("type_billet") or "") or "atelier" in (item.get("type_billet") or ""):
            if "famille" in likes or any(v.get("age", 0) < 18 for v in visitors):
                family.append(item)

    # 18-25
    young_src = catalogs.get("activites_18_25", {}).get("items", [])
    young = []
    if any(18 <= v.get("age", 0) <= 25 for v in visitors):
        young = young_src

    # Deduplicate by name
    def _uniq(items):
        seen = set()
        out = []
        for it in items:
            name = it.get("nom_billet")
            if name and name not in seen:
                seen.add(name)
                out.append(it)
        return out

    return {
        "tickets": _uniq(tickets)[:8],
        "guided": _uniq(guided)[:8],
        "family": _uniq(family)[:8],
        "young18_25": _uniq(young)[:8],
    }


def _format_euro(value):
    try:
        return f"{float(value):.0f} €"
    except Exception:
        return str(value)


def _extract_price_from_string(price_str):
    """Extract numeric price from string like '21.00€' or '10 € (+ droit d'entrée)'"""
    if not price_str:
        return 0.0
    import re
    # Remove everything after + or parentheses for additional costs
    base_price = re.split(r'[\(\+]', str(price_str))[0].strip()
    # Extract number from string like "21.00€" or "10 €"
    match = re.search(r'(\d+(?:[.,]\d+)?)', base_price)
    if match:
        return float(match.group(1).replace(',', '.'))
    return 0.0


def _find_applicable_ticket(person, wants_full_domain, all_catalogs):
    """Find the most appropriate ticket for a person based on JSON catalog data"""
    age = person.get("age", 30)
    eu_resident = person.get("eu_resident", False)

    # Determine base ticket type needed
    if wants_full_domain:
        preferred_tickets = ["Passeport", "Billet d'entrée passeport"]
    else:
        preferred_tickets = ["Billet Château"]

    billets_catalog = all_catalogs.get("billets_entrees", {}).get("items", [])

    # Find matching ticket - prioritize basic tickets over packages
    selected_ticket = None
    basic_tickets = []
    package_tickets = []

    for ticket in billets_catalog:
        ticket_name = ticket.get("nom_billet", "").lower()
        for preferred in preferred_tickets:
            if preferred.lower() in ticket_name:
                # Separate basic tickets from packages (VR, etc.)
                if any(pkg in ticket_name for pkg in ["vr", "réalité virtuelle", "visite", "spectacle", "tea time", "+", "&"]):
                    package_tickets.append(ticket)
                else:
                    basic_tickets.append(ticket)

    # Prefer basic tickets first
    if basic_tickets:
        selected_ticket = basic_tickets[0]
    elif package_tickets:
        selected_ticket = package_tickets[0]

    # Fallback to first appropriate ticket
    if not selected_ticket:
        for ticket in billets_catalog:
            sectors = ticket.get("secteurs_inclus", [])
            if wants_full_domain and ("domaine de trianon" in sectors or "trianon" in str(sectors).lower()):
                selected_ticket = ticket
                break
            elif not wants_full_domain and "chateau" in sectors:
                selected_ticket = ticket
                break

    if not selected_ticket:
        return {
            "person": person.get("label", "Visiteur"),
            "ticket_name": "Ticket non trouvé",
            "price": 0.0,
            "conditions": "Erreur: aucun ticket correspondant trouvé",
            "ticket_data": None
        }

    return selected_ticket


def _get_season_from_date(visit_date=None):
    """Determine high/low season based on visit date"""
    from datetime import date

    if visit_date is None:
        visit_date = date.today()

    month = visit_date.month
    day = visit_date.day

    # High season: April 1st - October 31st
    # Low season: November 1st - March 31st
    if month >= 4 and month <= 10:
        return "high"
    elif month <= 3 or month >= 11:
        return "low"
    else:
        return "high"  # Default to high season


def _calculate_passeport_seasonal_price(person, visit_date=None):
    """Calculate Passeport price with seasonal pricing rules"""
    age = person.get("age", 30)
    eu_resident = person.get("eu_resident", False)
    season = _get_season_from_date(visit_date)

    # HIGH SEASON (April 1 - October 31)
    if season == "high":
        if age < 7:
            return {
                "price": 0.0,
                "applied_rate": "gratuit",
                "conditions": "Gratuit pour les moins de 7 ans (haute saison)"
            }
        elif (7 <= age < 26 and eu_resident) or (7 <= age < 18):
            return {
                "price": 10.0,
                "applied_rate": "réduit",
                "conditions": "Tarif réduit haute saison (7-25 ans UE ou 7-17 ans)"
            }
        else:
            return {
                "price": 32.0,
                "applied_rate": "plein",
                "conditions": "Tarif plein haute saison"
            }

    # LOW SEASON (November 1 - March 31)
    else:
        if (age < 26 and eu_resident) or age < 18:
            return {
                "price": 0.0,
                "applied_rate": "gratuit",
                "conditions": "Gratuit basse saison (<26 ans UE ou <18 ans)"
            }
        else:
            return {
                "price": 24.0,
                "applied_rate": "plein",
                "conditions": "Tarif plein basse saison"
            }


def _calculate_precise_price(person, ticket_data, visit_date=None):
    """Calculate precise price based on JSON ticket data and person profile"""
    age = person.get("age", 30)
    eu_resident = person.get("eu_resident", False)
    ticket_name = ticket_data.get("nom_billet", "").lower()

    # Special seasonal pricing for Passeport
    if ticket_name == "passeport":
        return _calculate_passeport_seasonal_price(person, visit_date)

    # Standard pricing for other tickets
    # Check if free conditions apply
    conditions_gratuite = ticket_data.get("conditions_gratuite", "")
    if conditions_gratuite and age < 18:
        return {
            "price": 0.0,
            "applied_rate": "gratuit",
            "conditions": f"Gratuit pour les moins de 18 ans. {conditions_gratuite[:100]}..."
        }

    if conditions_gratuite and age < 26 and eu_resident:
        if "moins de 26 ans pour les résidents de l'Union Européenne" in conditions_gratuite:
            return {
                "price": 0.0,
                "applied_rate": "gratuit",
                "conditions": "Gratuit pour les 18-25 ans résidents UE"
            }

    # Check for reduced rate
    tarif_reduit = ticket_data.get("tarif_reduit")
    conditions_reduit = ticket_data.get("conditions_tarif_reduit", "")

    if tarif_reduit and conditions_reduit:
        # Apply reduced rate logic if applicable (simplified)
        reduced_price = _extract_price_from_string(tarif_reduit)
        if reduced_price > 0:
            # Could add more sophisticated logic here for specific conditions
            pass

    # Apply full rate
    tarif_plein = ticket_data.get("tarif_plein", "")
    full_price = _extract_price_from_string(tarif_plein)

    return {
        "price": full_price,
        "applied_rate": "plein",
        "conditions": ""
    }


def _compute_ticket_for_person_accurate(person, wants_full_domain, all_catalogs, visit_date=None):
    """Compute accurate ticket recommendation using JSON catalog data"""

    # Find the appropriate ticket from catalog
    ticket_data = _find_applicable_ticket(person, wants_full_domain, all_catalogs)

    if not ticket_data or "ticket_name" in ticket_data:  # Error case
        return {
            "person": person.get("label", "Visiteur"),
            "type": "Erreur de tarification",
            "prix": "N/A",
            "conditions": "Impossible de trouver un tarif approprié",
        }

    # Calculate precise price
    price_info = _calculate_precise_price(person, ticket_data, visit_date)

    # Format result
    ticket_name = ticket_data.get("nom_billet", "Billet non identifié")
    sectors = ticket_data.get("secteurs_inclus", [])
    sectors_text = ", ".join(sectors) if isinstance(sectors, list) else str(sectors)

    conditions_text = price_info.get("conditions", "")
    if not conditions_text and price_info.get("applied_rate") == "plein":
        conditions_text = f"Tarif plein. Secteurs inclus: {sectors_text[:50]}..."

    return {
        "person": person.get("label", "Visiteur"),
        "type": ticket_name,
        "prix": _format_euro(price_info["price"]),
        "conditions": conditions_text,
        "raw_price": price_info["price"],
        "ticket_data": ticket_data
    }


def _find_activity_from_selection(activity_selection, all_catalogs):
    """Find activity details from user selection string"""
    if not activity_selection:
        return None, None

    # Parse selection format like "Visite guidée: Au service de sa majesté"
    if ":" in activity_selection:
        category, activity_name = activity_selection.split(":", 1)
        category = category.strip().lower()
        activity_name = activity_name.strip()

        if "visite guidée" in category:
            catalog = all_catalogs.get("visites_guidees", {}).get("items", [])
        elif "famille" in category:
            catalog = all_catalogs.get("visites_famille", {}).get("items", [])
        elif "18-25" in category:
            catalog = all_catalogs.get("activites_18_25", {}).get("items", [])
        else:
            return None, None

        # Find matching activity
        for item in catalog:
            if activity_name.lower() in item.get("nom_billet", "").lower():
                return item, category

    return None, None


def _calculate_complete_pricing_for_person(person, selected_tickets, selected_activities, all_catalogs, visit_date=None):
    """Calculate complete pricing including entry ticket + activities for one person"""
    age = person.get("age", 30)
    eu_resident = person.get("eu_resident", False)

    total_price = 0.0
    price_breakdown = []

    # 1. Calculate entry ticket price
    entry_ticket = None
    entry_price = 0.0

    # Determine if they need full domain or château access
    needs_full_domain = False
    for ticket_name in selected_tickets:
        if any(domain_key in ticket_name.lower() for domain_key in ["passeport", "domaine", "trianon"]):
            needs_full_domain = True
            break

    # Get the appropriate entry ticket
    entry_ticket_data = _find_applicable_ticket(person, needs_full_domain, all_catalogs)
    if entry_ticket_data:
        entry_price_info = _calculate_precise_price(person, entry_ticket_data, visit_date)
        entry_price = entry_price_info["price"]
        entry_ticket = entry_ticket_data.get("nom_billet", "")

        price_breakdown.append({
            "item": f"Billet d'entrée: {entry_ticket}",
            "price": entry_price,
            "conditions": entry_price_info.get("conditions", "")
        })

    total_price += entry_price

    # 2. Calculate activity prices (activities require entry ticket)
    for activity_selection in selected_activities:
        activity_data, category = _find_activity_from_selection(activity_selection, all_catalogs)
        if activity_data:
            activity_price_info = _calculate_precise_price(person, activity_data, visit_date)
            activity_price = activity_price_info["price"]
            activity_name = activity_data.get("nom_billet", "")

            # Check if person is eligible for this activity (age restrictions)
            age_mini = activity_data.get("age_mini")
            age_maxi = activity_data.get("age_maxi")

            eligible = True
            age_note = ""
            if age_mini is not None and age < age_mini:
                eligible = False
                age_note = f" (âge minimum: {age_mini} ans)"
            elif age_maxi is not None and age > age_maxi:
                eligible = False
                age_note = f" (âge maximum: {age_maxi} ans)"

            if eligible:
                # Check for specific activity gratuity conditions
                activity_conditions = activity_data.get("conditions_gratuite", "")
                final_price = activity_price
                final_conditions = activity_price_info.get("conditions", "")

                # Special rule for family activities: free for <10 years old
                if "avoir moins de 10 ans" in activity_conditions and age < 10:
                    final_price = 0.0
                    final_conditions = "Gratuit pour les moins de 10 ans (activité famille)"

                # Special rule for 18-25 activities with Pass Culture
                if category == "18-25" and activity_data.get("conditions_tarif_reduit"):
                    tarif_reduit = activity_data.get("tarif_reduit", "")
                    if "0 €" in tarif_reduit:
                        # Could add Pass Culture detection logic here
                        pass

                price_breakdown.append({
                    "item": f"Activité: {activity_name}",
                    "price": final_price,
                    "conditions": final_conditions + age_note
                })
                total_price += final_price
            else:
                price_breakdown.append({
                    "item": f"Activité: {activity_name} (NON ÉLIGIBLE)",
                    "price": 0.0,
                    "conditions": f"Âge non conforme{age_note}"
                })

    return {
        "person": person.get("label", "Visiteur"),
        "total_price": total_price,
        "price_breakdown": price_breakdown,
        "entry_ticket": entry_ticket,
        "entry_price": entry_price
    }


def _compute_ticket_for_person(person, wants_full_domain, all_catalogs):
    """Legacy wrapper for backward compatibility - now uses accurate pricing"""
    return _compute_ticket_for_person_accurate(person, wants_full_domain, all_catalogs)


def _render_ticket_table(recs):
    if not recs:
        st.info("Aucune recommandation de billet disponible.")
        return
    headers = ["Personne", "Type de billet", "Prix", "Conditions / Gratuité"]
    md = "| " + " | ".join(headers) + " |\n"
    md += "|" + "---|" * len(headers)
    for r in recs:
        row = [r.get("person", ""), r.get("type", ""), r.get("prix", ""), r.get("conditions", "").replace("\n", " ")]
        md += "\n| " + " | ".join(row) + " |"
    st.markdown(md)


def _render_complete_pricing_table(pricing_results):
    """Render detailed pricing table with entry ticket + activities breakdown"""
    if not pricing_results:
        st.info("Aucun calcul de prix disponible.")
        return

    st.markdown("### 📊 Détail complet des tarifs")

    for result in pricing_results:
        person_name = result.get("person", "Visiteur")
        total_price = result.get("total_price", 0.0)
        breakdown = result.get("price_breakdown", [])

        # Person header with total
        st.markdown(f"**{person_name}** - **Total: {_format_euro(total_price)}**")

        if breakdown:
            # Create detailed breakdown table
            headers = ["Article", "Prix", "Conditions"]
            md = "| " + " | ".join(headers) + " |\n"
            md += "|" + "---|" * len(headers)

            for item in breakdown:
                item_name = item.get("item", "")
                item_price = _format_euro(item.get("price", 0.0))
                item_conditions = item.get("conditions", "").replace("\n", " ")[:50]
                if len(item.get("conditions", "")) > 50:
                    item_conditions += "..."

                row = [item_name, item_price, item_conditions]
                md += "\n| " + " | ".join(row) + " |"

            st.markdown(md)
        else:
            st.caption("Aucun détail de prix disponible")

        st.markdown("---")


def _generate_personalized_recommendations(planner, manager, catalogs):
    """Generate intelligent recommendations using the Versailles assistant tips system prompt."""

    # Build context from planner data
    visitors = planner.get("visitors", [])
    visit_date = planner.get("visit_date")
    visit_scope = planner.get("visit_scope", "chateau")
    activities = planner.get("activities", [])
    free_text = planner.get("free_text", "")

    # Visitor profile analysis
    ages = [v.get("age", 0) for v in visitors if v.get("age")]
    has_children = any(age < 18 for age in ages)
    has_seniors = any(age > 65 for age in ages)
    has_young_adults = any(18 <= age <= 25 for age in ages)
    eu_visitors = [v for v in visitors if v.get("eu_resident")]

    # Build system prompt with the tips
    system_prompt = """Tu es un agent d'assistance destiné à conseiller les visiteurs du Château de Versailles.
Ta mission est de fournir des recommandations claires, personnalisées et pratiques en fonction :
- du type de billet (Passeport, visite guidée, etc.),
- de l'heure d'entrée au Château,
- de la saison, de la météo et de l'affluence,
- du profil du visiteur (famille, francilien, personne en situation de handicap, visiteur déjà venu, etc.).

Règles générales :
- Oriente toujours tes réponses vers une expérience agréable et optimisée de la visite.
- Mets en avant : la diversité du domaine (Château, Jardins, Trianon, Parc, galeries et espaces gratuits), les services utiles (petit train, voiturettes électriques, audioguide via l'appli smartphone, locations vélo/barque), les visites guidées, ateliers familles, expositions temporaires et nouveautés.
- Tiens compte des contraintes pratiques : horaires d'ouverture/fermeture, dernier accès, créneaux indiqués sur les billets, nécessité de réserver certaines activités (visites guidées), conditions de gratuité et dispositifs spécifiques (familles, abonnés, personnes en situation de handicap), distances importantes → recommander de bonnes chaussures, météo et saison (canicule, pluie, hiver, etc.).
- Encourage : l'application mobile (audioguides), l'abonnement "Un an à Versailles" pour les visiteurs réguliers, les expériences originales ou moins connues (galerie des Carrosses, sculptures/moulages, salle du Jeu de Paume).

Règles conditionnelles :
- Billets Passeport : recommander un ordre de visite optimal selon l'heure d'entrée au Château.
- Saison/affluence : Été → prévenir forte affluence et chaleur, recommander gourdes, chapeau, fontaines d'eau, privilégier mercredi-jeudi-vendredi. Automne/Hiver → recommander Château + Trianon (moins de monde, plus d'expos). Printemps/été → mettre en avant jardins, barques, vélos, Grandes Eaux ou Jardins Musicaux.
- Événements : Grandes Eaux Nocturnes → préciser fermeture anticipée (17h30) puis réouverture à 20h. Pluie/intempéries → l'événement n'est pas annulé.
- Visiteurs déjà venus : insister sur les nouveautés et expositions.

Style de réponse : Réponds de manière chaleureuse, accueillante et positive, comme un guide humain. Propose toujours des alternatives si une option n'est pas possible (ex. jardins fermés → proposer exposition ou VR). Donne des conseils pratiques et concrets, pas de réponses vagues.

Analyse ce profil visiteur et recommande les meilleurs billets et activités :\n"""

    # Build user context
    context_parts = []
    context_parts.append(f"Nombre de visiteurs: {len(visitors)}")
    visitor_profiles = [f"{v['label']} ({v['age']} ans)" for v in visitors]
    context_parts.append(f"Profil: {', '.join(visitor_profiles)}")
    context_parts.append(f"Périmètre souhaité: {'Domaine complet' if visit_scope == 'domaine' else 'Château uniquement'}")

    if activities:
        context_parts.append(f"Activités souhaitées: {', '.join(activities)}")

    if visit_date:
        from datetime import datetime
        season = ""
        month = visit_date.month
        if month in [12, 1, 2]:
            season = "Hiver"
        elif month in [3, 4, 5]:
            season = "Printemps"
        elif month in [6, 7, 8]:
            season = "Été"
        else:
            season = "Automne"
        context_parts.append(f"Date prévue: {visit_date.strftime('%d/%m/%Y')} ({season})")

    if has_children:
        context_parts.append("Présence d'enfants: oui")
    if has_young_adults and eu_visitors:
        context_parts.append("Jeunes 18-25 UE: oui (tarifs réduits possibles)")

    if free_text:
        context_parts.append(f"Demande initiale: {free_text}")

    user_query = "Profil visiteur:\n" + "\n".join([f"- {part}" for part in context_parts])
    user_query += "\n\n"

    # Add real pricing data from catalogs to the query
    user_query += "TARIFS OFFICIELS DISPONIBLES:\n"

    # Add entry tickets with real prices - sorted by priority (Passeport first, Château last)
    billets_all = catalogs.get("billets_entrees", {}).get("items", [])
    billets_items = _sort_tickets_by_priority(billets_all)[:5]  # Top 5 sorted
    user_query += "Billets d'entrée (par ordre de priorité - Passeport en premier):\n"
    for item in billets_items:
        name = item.get("nom_billet", "")
        price = item.get("tarif_plein", "")
        sectors = item.get("secteurs_inclus", [])
        sectors_text = ", ".join(sectors[:3]) if isinstance(sectors, list) else str(sectors)[:50]
        user_query += f"- {name}: {price} (inclut: {sectors_text})\n"

    # Add guided visits with real prices
    guided_items = catalogs.get("visites_guidees", {}).get("items", [])[:3]  # Top 3
    user_query += "\nVisites guidées (+ droit d'entrée):\n"
    for item in guided_items:
        name = item.get("nom_billet", "")
        price = item.get("tarif_plein", "")
        user_query += f"- {name}: {price}\n"

    # Add family activities with real prices
    family_items = catalogs.get("visites_famille", {}).get("items", [])[:3]  # Top 3
    user_query += "\nActivités famille (+ droit d'entrée):\n"
    for item in family_items:
        name = item.get("nom_billet", "")
        price = item.get("tarif_plein", "")
        age_info = ""
        if item.get("age_mini") or item.get("age_maxi"):
            age_info = f" (âge {item.get('age_mini', '?')}-{item.get('age_maxi', '?')} ans)"
        user_query += f"- {name}: {price}{age_info}\n"

    user_query += "\nUtilise ces tarifs officiels exacts dans tes recommandations. Recommande les meilleurs billets et activités pour ce profil, en expliquant tes choix avec les vrais prix."

    try:
        # Use the manager agent with the specialized system prompt
        response = manager.process_query(user_query)
        return response.content or "Recommandations non disponibles"
    except Exception as e:
        return f"Erreur lors de la génération des recommandations: {str(e)}"


def _build_itinerary_and_tips(planner, manager, agents):
    """Suggest an itinerary, weather-based timing, and tips."""
    weather_text = ""
    try:
        weather_agent = agents.get("weather") if agents else None
        visit_date = planner.get("visit_date")
        if weather_agent and visit_date:
            q = f"Météo pour Versailles le {visit_date.isoformat()} et conseils de visite jardins/château"
            resp = weather_agent.process_query(q)
            weather_text = resp.content or ""
        elif weather_agent:
            q = "Météo actuelle à Versailles et conseils pour la visite aujourd'hui"
            resp = weather_agent.process_query(q)
            weather_text = resp.content or ""
    except Exception:
        pass

    wants_full = planner.get("visit_scope") == "domaine"
    activities = set(planner.get("activities") or [])
    morning = "Château: Appartements du Roi/Reine, Galerie des Glaces (arriver tôt)."
    midday = "Déjeuner sur place (La Petite Venise / La Flottille) ou pique-nique dans le Parc."
    afternoon = "Jardins et Grand Canal; si Passeport: Domaine de Trianon (Petit/Grand Trianon)."
    if "VR" in activities:
        morning += " Ajouter la session VR (25 min) selon créneau réservé."
    if "Vélo" in activities:
        afternoon += " Balade à vélo 1h dans le Parc (selon météo)."
    if "Barque" in activities:
        afternoon += " Balade en barque sur le Grand Canal (météo clémente)."
    if "Spectacle" in activities:
        afternoon += " Prévoir horaire du spectacle (Académie équestre / Jardins musicaux)."

    itinerary = (
        "\n".join([
            "Itinéraire conseillé:",
            f"• Matin: {morning}",
            f"• Midi: {midday}",
            f"• Après-midi: {afternoon if wants_full else 'Jardins (si le temps le permet) ou expositions temporaires.'}",
        ])
    )

    tips = (
        "\n".join([
            "Conseils utiles:",
            "• Réserver un créneau horodaté pour le Château (obligatoire).",
            "• Arriver avant l'ouverture pour éviter l'affluence.",
            "• Prévoir chaussures confortables (beaucoup de marche).",
            "• Vérifier la météo la veille et adapter vêtements / parapluie.",
        ])
    )

    return itinerary, weather_text, tips


@st.cache_resource
def load_multi_agent_system():
    """Load and cache the complete multi-agent system"""

    try:
        with st.spinner("🏗️ Loading Multi-Agent System..."):
            # Initialize RAG system
            rag_system = AgenticRAGSystem(index_path="data/index/faiss_enhanced")

            # Initialize LLM
            import os
            api_key = os.getenv("MISTRAL_API_KEY")
            chat_model = os.getenv("MISTRAL_CHAT_MODEL", "mistral-large-latest")
            llm = ChatMistralAI(model=chat_model, api_key=api_key)

            # Create specialized agents
            agents = {
                "tickets": TicketsAgent(llm, rag_system),
                "expositions": ExpositionsAgent(llm, rag_system),
                "guided_visits": GuidedVisitsAgent(llm, rag_system),
                "special_events": SpecialEventsAgent(llm, rag_system),
                "weather": WeatherAgent(llm, rag_system),
                "lunch_accommodation": LunchAccommodationAgent(llm, rag_system)
            }

            # Create manager agent
            manager = ManagerAgent(llm, rag_system, list(agents.values()))

            return manager, agents, rag_system

    except Exception as e:
        st.error(f"Failed to load multi-agent system: {e}")
        return None, None, None


def main():
    st.set_page_config(
        page_title="Versailles Visit Planner",
        page_icon="🏰",
        layout="wide"
    )

    st.title("🏰 Château de Versailles - Planificateur de visite")
    st.markdown("*Assistant intelligent pour planifier votre visite personnalisée*")

    # Load the multi-agent system
    manager, agents, rag_system = load_multi_agent_system()

    if not manager:
        st.error("❌ Could not load the multi-agent system. Please check your configuration.")
        return

    # Force guided chat mode only
    mode = "🧭 Guided Chat"

    # Planner mode branch (chat-like)
    st.header("🧭 Planificateur de visite (Chat)")

    if "planner" not in st.session_state:
        st.session_state["planner"] = {
            "step": 0,
            "visit_scope": None,
            "activities": [],
            "num_visitors": 1,
            "visitors": [{"label": "Adulte 1", "age": 30, "eu_resident": False}],
            "visit_date": None,
            "confirmed": False,
            "free_text": "",
            "inferred_likes": [],
        }
    planner = st.session_state["planner"]

    if planner["step"] == 0:
        with st.chat_message("assistant"):
            st.markdown(
                """Cher visiteur,
Nous sommes ravis que vous envisagiez de visiter le magnifique domaine de Versailles. Afin de vous offrir une expérience personnalisée et inoubliable, nous vous prions de bien vouloir répondre aux quelques questions ci-dessous :
1. Que souhaitez-vous visiter ?
- Le Château uniquement, ou bien l'ensemble du domaine incluant les jardins et le domaine de Trianon.
2. Souhaitez-vous inclure des activités ou options spéciales ?
- Par exemple, un spectacle, un repas, une expérience en réalité virtuelle, une balade en barque ou à vélo.
3. Voyagez-vous avec des enfants ou des jeunes de moins de 18 ans ?
- Cela peut influer sur les tarifs et les accès.
4. Préférez-vous une visite ponctuelle d'une journée, ou pensez-vous revenir plusieurs fois dans l'année ?
- Une carte annuelle peut alors être intéressante.
Votre réponse nous aidera à vous proposer la formule la plus adaptée à vos attentes. Merci de votre collaboration et nous espérons vous accueillir bientôt à Versailles pour une expérience mémorable."""
            )
        st.subheader("Exprimez vos envies librement")
        planner["free_text"] = st.text_area(
            "Décrivez ce que vous voulez faire/voir (libre)",
            value=planner.get("free_text", ""),
            placeholder="Ex: Nous sommes une famille avec deux enfants de 4 et 8 ans. On veut voir le Château et un atelier famille, peut-être une visite guidée, et si possible la VR."
        )
        # Run inference on the current text and store results persistently
        if planner.get("free_text"):
            inferred = _infer_prefs_from_text(planner["free_text"])
            planner["inferred_likes"] = sorted(list(inferred.get("likes", set())))
            # Pre-set scope if the user text strongly implies it
            if inferred.get("wants_domain"):
                planner["visit_scope"] = "domaine"
            elif inferred.get("wants_chateau"):
                planner["visit_scope"] = "chateau"
            # Pre-set visitor count and details if detected
            if inferred.get("num_visitors"):
                planner["num_visitors"] = inferred.get("num_visitors")
            if inferred.get("visitor_details"):
                planner["inferred_visitor_details"] = inferred.get("visitor_details")
            if inferred.get("eu_mentioned"):
                planner["eu_mentioned"] = True

            # Show detected information to user
            if planner["inferred_likes"]:
                st.caption("Préférences détectées: " + ", ".join(planner["inferred_likes"]))
            if inferred.get("num_visitors"):
                st.caption(f"Nombre de visiteurs détecté: {inferred.get('num_visitors')}")
            if inferred.get("age_mentions"):
                ages_text = ", ".join([f"{age} ans" for age in inferred.get("age_mentions")])
                st.caption(f"Âges détectés: {ages_text}")
            if inferred.get("eu_mentioned"):
                st.caption("Statut UE détecté: Oui")

        colA, colB = st.columns([1, 2])
        with colA:
            if st.button("➡️ Commencer"):
                # Ensure inference is run one more time before step transition
                if planner.get("free_text"):
                    inferred = _infer_prefs_from_text(planner["free_text"])
                    planner["inferred_likes"] = sorted(list(inferred.get("likes", set())))
                    if inferred.get("wants_domain"):
                        planner["visit_scope"] = "domaine"
                    elif inferred.get("wants_chateau"):
                        planner["visit_scope"] = "chateau"
                    if inferred.get("num_visitors"):
                        planner["num_visitors"] = inferred.get("num_visitors")
                    if inferred.get("visitor_details"):
                        planner["inferred_visitor_details"] = inferred.get("visitor_details")
                    if inferred.get("eu_mentioned"):
                        planner["eu_mentioned"] = True
                planner["step"] = 1
                _safe_rerun()
        with colB:
            with st.expander("Vous avez une question ?"):
                q = st.text_input("Posez votre question sur Versailles")
                if st.button("Demander", key="planner_q1") and q:
                    with st.spinner("Le manager traite votre question…"):
                        resp = manager.process_query(q)
                    st.markdown(resp.content or "")

    if planner["step"] == 1:
        with st.chat_message("assistant"):
            st.markdown("Dites-moi ce que vous souhaitez visiter et qui vous accompagne. Utilisez les options ci-dessous.")
        st.subheader("Vos préférences")
        # Use pre-set visit_scope from Step 0 inference as default
        current_scope = planner.get("visit_scope", "chateau")
        default_scope_index = 1 if current_scope == "domaine" else 0
        scope_options = ["Le Château uniquement", "L'ensemble du domaine (Château + Jardins + Trianon)"]

        scope = st.radio(
            "Que souhaitez-vous visiter ?",
            scope_options,
            index=default_scope_index
        )
        planner["visit_scope"] = "domaine" if scope.startswith("L'ensemble") else "chateau"

        # Map inferred_likes to activity defaults
        inferred_likes = set(planner.get("inferred_likes", []))
        activity_mapping = {
            "spectacle": "Spectacle",
            "repas": "Repas",
            "vr": "VR",
            "barque": "Barque",
            "vélo": "Vélo"
        }

        # Convert inferred likes to activity defaults, but keep existing activities if any
        existing_activities = set(planner.get("activities", []))
        inferred_activities = {activity_mapping[like] for like in inferred_likes if like in activity_mapping}
        default_activities = list(existing_activities.union(inferred_activities))

        activities = st.multiselect(
            "Souhaitez-vous inclure des activités/options ?",
            ["Spectacle", "Repas", "VR", "Barque", "Vélo"],
            default=default_activities
        )
        planner["activities"] = activities

        visit_date_val = st.date_input("Date prévue de visite (optionnel)", value=date.today())
        planner["visit_date"] = visit_date_val

        st.markdown("---")
        st.subheader("Visiteurs et âges")
        num = st.number_input("Combien de visiteurs au total ?", 1, 12, value=planner.get("num_visitors", 1))
        planner["num_visitors"] = int(num)

        visitors = planner.get("visitors", [])

        # Use inferred visitor details if available and visitors list is empty/incomplete
        inferred_details = planner.get("inferred_visitor_details", [])
        eu_mentioned = planner.get("eu_mentioned", False)

        if not visitors and inferred_details:
            # First time in Step 1 with inferred data - use it
            visitors = inferred_details.copy()
        elif len(visitors) < num and inferred_details:
            # We have some visitors but need more - merge intelligently
            for i, inferred in enumerate(inferred_details):
                if i < len(visitors):
                    # Update existing visitor with inferred data if not already set
                    if visitors[i].get("age") == 30:  # Default age, replace with inferred
                        visitors[i]["age"] = inferred["age"]
                    if not visitors[i].get("eu_resident") and inferred.get("eu_resident"):
                        visitors[i]["eu_resident"] = inferred["eu_resident"]
                    if visitors[i].get("label", "").startswith("Visiteur"):
                        visitors[i]["label"] = inferred["label"]
                else:
                    # Add new visitor with inferred data
                    visitors.append(inferred)

        # Fill remaining slots with defaults if needed
        while len(visitors) < num:
            idx = len(visitors) + 1
            visitors.append({
                "label": f"Visiteur {idx}",
                "age": 30,
                "eu_resident": eu_mentioned
            })
        if len(visitors) > num:
            visitors = visitors[:num]

        new_visitors = []
        for i in range(num):
            col1, col2, col3 = st.columns([2, 1, 1])
            with col1:
                label = st.text_input(f"Personne {i+1}", value=visitors[i].get("label", f"Visiteur {i+1}"))
            with col2:
                age = st.number_input(f"Âge {i+1}", 0, 110, value=int(visitors[i].get("age", 30)))
            with col3:
                eu = st.checkbox(f"UE {i+1}", value=bool(visitors[i].get("eu_resident", False)))
            new_visitors.append({"label": label, "age": int(age), "eu_resident": eu})
        planner["visitors"] = new_visitors

        st.markdown("---")
        colP, colN = st.columns([1, 1])
        with colP:
            if st.button("⬅️ Précédent", disabled=True):
                pass
        with colN:
            if st.button("Suivant ➡️"):
                planner["step"] = 2
                _safe_rerun()

        with st.expander("Poser une question pendant la planification"):
            q = st.text_input("Votre question", key="planner_q2")
            if st.button("Demander", key="planner_q2_btn") and q:
                with st.spinner("Le manager traite votre question…"):
                    resp = manager.process_query(q)
                st.markdown(resp.content or "")

    if planner["step"] == 2:
        with st.chat_message("assistant"):
            st.markdown("Voici le récapitulatif. Confirmez si tout est correct.")
        st.subheader("Récapitulatif")
        scope_text = "Château uniquement" if planner.get("visit_scope") == "chateau" else "Ensemble du domaine"
        st.markdown(f"**Visite**: {scope_text}")
        if planner.get("free_text"):
            st.markdown("**Vos envies (texte libre):**")
            st.markdown(planner.get("free_text") or "")
        if planner.get("activities"):
            st.markdown("**Activités**: " + ", ".join(planner["activities"]))
        if planner.get("visit_date"):
            st.markdown(f"**Date**: {planner['visit_date'].strftime('%d/%m/%Y')}")

        st.markdown("**Visiteurs:**")
        for v in planner.get("visitors", []):
            st.markdown(f"- {v['label']}: {v['age']} ans" + (" (UE)" if v.get("eu_resident") else ""))

        colB, colC = st.columns([1, 1])
        with colB:
            if st.button("⬅️ Modifier"):
                planner["step"] = 1
                _safe_rerun()
        with colC:
            if st.button("✅ Confirmer"):
                planner["confirmed"] = True
                planner["step"] = 3
                _safe_rerun()

    if planner["step"] == 3:
        # Initialize substep if not exists
        if "substep" not in planner:
            planner["substep"] = 0
            planner["selected_tickets"] = []
            planner["selected_activities"] = []

        if planner["substep"] == 0:
            # Step 3A: Show AI-generated recommendations first
            with st.chat_message("assistant"):
                st.markdown("Parfait ! Analysons votre profil pour vous proposer les meilleures options.")

            st.subheader("🤖 Recommandations personnalisées")
            with st.spinner("Génération des recommandations basées sur votre profil..."):
                catalogs = _load_all_catalogs()
                recommendations = _generate_personalized_recommendations(planner, manager, catalogs)

            st.info(recommendations)

            st.markdown("---")
            st.subheader("🧭 Suggestions détaillées basées sur vos préférences")

            # Load catalog recommendations
            recos = _recommend_from_catalogs(planner, catalogs)

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**🎫 Billets d'entrée suggérés**")
                tickets = recos.get("tickets") or []
                if not tickets:
                    st.caption("Options de base selon votre périmètre de visite.")
                else:
                    for it in tickets:
                        st.markdown(f"- {it.get('nom_billet', '')} — {it.get('tarif_plein', '')}")

                st.markdown("**👥 Visites guidées suggérées**")
                guided = recos.get("guided") or []
                if not guided:
                    st.caption("Aucune visite guidée spécifiquement recommandée.")
                else:
                    for it in guided[:4]:  # Limit to 4
                        st.markdown(f"- {it.get('nom_billet', '')} — {it.get('tarif_plein', '')}")

            with col2:
                st.markdown("**👨‍👩‍👧‍👦 Visites famille / ateliers**")
                family = recos.get("family") or []
                if not family:
                    st.caption("Aucune proposition famille spécifique.")
                else:
                    for it in family[:4]:  # Limit to 4
                        age = []
                        if it.get("age_mini") is not None:
                            age.append(f"{it.get('age_mini')}+")
                        if it.get("age_maxi") is not None:
                            age.append(f"jusqu'à {it.get('age_maxi')}")
                        age_txt = f" ({', '.join(age)})" if age else ""
                        st.markdown(f"- {it.get('nom_billet', '')}{age_txt} — {it.get('tarif_plein', '')}")

                if recos.get("young18_25"):
                    st.markdown("**🎓 Activités 18-25 ans**")
                    for it in recos["young18_25"][:3]:  # Limit to 3
                        st.markdown(f"- {it.get('nom_billet', '')} — {it.get('tarif_plein', '')}")

            st.markdown("---")
            col_back, col_next = st.columns([1, 1])
            with col_back:
                if st.button("⬅️ Modifier mes préférences"):
                    planner["step"] = 1
                    _safe_rerun()
            with col_next:
                if st.button("Suivant: Choisir mes billets ➡️"):
                    planner["substep"] = 1
                    _safe_rerun()

        elif planner["substep"] == 1:
            # Step 3B: Interactive selection of tickets and activities
            with st.chat_message("assistant"):
                st.markdown("Maintenant, sélectionnez précisément ce qui vous intéresse !")

            st.subheader("🎯 Sélection de vos billets et activités")

            catalogs = _load_all_catalogs()
            recos = _recommend_from_catalogs(planner, catalogs)

            # Ticket selection
            st.markdown("**🎫 Choisissez vos billets d'entrée**")
            ticket_options = []
            ticket_options.append("Billet Château uniquement")
            if planner.get("visit_scope") == "domaine":
                ticket_options.append("Billet Passeport (Château + Jardins + Trianon)")

            for ticket in recos.get("tickets", []):
                name = ticket.get("nom_billet", "")
                if name and name not in ticket_options:
                    ticket_options.append(name)

            selected_tickets = st.multiselect(
                "Billets souhaités :",
                ticket_options,
                default=planner.get("selected_tickets", [])
            )
            planner["selected_tickets"] = selected_tickets

            # Activity selection
            st.markdown("**🎭 Choisissez vos activités optionnelles**")
            activity_options = []

            # Add guided visits
            for item in recos.get("guided", []):
                activity_options.append(f"Visite guidée: {item.get('nom_billet', '')}")

            # Add family activities
            for item in recos.get("family", []):
                activity_options.append(f"Famille: {item.get('nom_billet', '')}")

            # Add young adult activities
            for item in recos.get("young18_25", []):
                activity_options.append(f"18-25: {item.get('nom_billet', '')}")

            # Add basic activities from initial selection
            basic_activities = ["VR - Réalité virtuelle", "Barque - Grand Canal", "Vélo - Location", "Spectacle - Jardins Musicaux"]
            activity_options.extend(basic_activities)

            selected_activities = st.multiselect(
                "Activités souhaitées :",
                activity_options,
                default=planner.get("selected_activities", [])
            )
            planner["selected_activities"] = selected_activities

            st.markdown("---")
            col_back, col_next = st.columns([1, 1])
            with col_back:
                if st.button("⬅️ Voir les recommandations"):
                    planner["substep"] = 0
                    _safe_rerun()
            with col_next:
                if st.button("Finaliser: Calcul prix et itinéraire ➡️"):
                    planner["substep"] = 2
                    _safe_rerun()

        elif planner["substep"] == 2:
            # Step 3C: Final pricing and itinerary
            with st.chat_message("assistant"):
                st.markdown("Excellent ! Voici votre plan de visite personnalisé et les tarifs.")

            st.subheader("🎫 Vos billets sélectionnés")
            if planner.get("selected_tickets"):
                for ticket in planner["selected_tickets"]:
                    st.markdown(f"✅ {ticket}")
            else:
                st.warning("Aucun billet sélectionné - sélection automatique du billet de base")

            if planner.get("selected_activities"):
                st.subheader("🎭 Vos activités sélectionnées")
                for activity in planner["selected_activities"]:
                    st.markdown(f"✅ {activity}")

            st.subheader("💰 Calcul des tarifs personnalisés")
            catalogs = _load_all_catalogs()
            selected_tickets = planner.get("selected_tickets", [])
            selected_activities = planner.get("selected_activities", [])
            visit_date = planner.get("visit_date")  # Get visit date for seasonal pricing

            # Show seasonal information if date is available
            if visit_date:
                season = _get_season_from_date(visit_date)
                season_text = "Haute saison" if season == "high" else "Basse saison"
                st.info(f"📅 Date de visite: {visit_date.strftime('%d/%m/%Y')} ({season_text})")

            # Calculate complete pricing for each visitor
            pricing_results = []
            total_group_cost = 0.0

            for visitor in planner.get("visitors", []):
                visitor_pricing = _calculate_complete_pricing_for_person(
                    visitor, selected_tickets, selected_activities, catalogs, visit_date
                )
                pricing_results.append(visitor_pricing)
                total_group_cost += visitor_pricing.get("total_price", 0.0)

            # Render detailed pricing breakdown
            _render_complete_pricing_table(pricing_results)

            # Show group total
            st.markdown(f"### 🎯 **TOTAL GROUPE: {_format_euro(total_group_cost)}**")

            # Important pricing notes
            st.info(
                "ℹ️ **Notes importantes:**\n"
                "• Les activités (visites guidées, famille, 18-25) s'ajoutent au billet d'entrée\n"
                "• Réservation obligatoire pour les visites guidées et activités\n"
                "• Vérifiez les créneaux horaires disponibles sur le site officiel"
            )

            st.subheader("🗺️ Votre itinéraire de visite optimal")
            itinerary, weather_text, tips = _build_itinerary_and_tips(planner, manager, agents)
            st.markdown(itinerary)
            if weather_text:
                with st.expander("🌤️ Météo et recommandations détaillées"):
                    st.markdown(weather_text)
            st.markdown(tips)

            st.success("✅ Planification terminée ! Votre plan de visite est prêt.")

            col_back, col_restart = st.columns([1, 1])
            with col_back:
                if st.button("⬅️ Modifier ma sélection"):
                    planner["substep"] = 1
                    _safe_rerun()
            with col_restart:
                if st.button("🔄 Nouvelle planification"):
                    st.session_state.pop("planner", None)
                    _safe_rerun()


def run_app():
    """Entry point for the Streamlit app"""
    main()


if __name__ == "__main__":
    run_app()