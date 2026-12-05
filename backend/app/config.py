ROLE_COLLECTIONS: dict[str, list[str]] = {
    "corporate_counsel": ["contracts", "ip", "general"],
    "litigation_counsel": ["litigation", "ip", "general"],
    "compliance_officer": ["compliance", "general"],
    "paralegal": ["contracts", "general"],
    "general_counsel": ["general", "contracts", "litigation", "compliance", "ip"],
}