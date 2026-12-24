"""mvr — MedVision Research : segmentation BUSI, ARA-U-Net++ et protocole d'évaluation."""
try:  # utilise le magasin de certificats du système (proxy/antivirus inspectant TLS) ; sans effet sinon
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass
