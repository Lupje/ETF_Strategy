"""Ticker universe used in the research, grouped by role."""

US_EQUITY = ["SPY", "QQQ", "IWM", "MDY", "DIA", "VTI", "IWD", "IWF", "RSP", "VUG", "VTV",
             "MTUM", "USMV", "QUAL", "VLUE", "SCHD"]
INTL_EQUITY = ["EFA", "EEM", "VEA", "VWO", "VEU", "SCZ", "VSS", "VXUS", "EWJ", "FEZ", "VGK",
               "ACWI", "VT"]
BONDS = ["TLT", "IEF", "IEI", "SHY", "BIL", "SHV", "AGG", "BND", "LQD", "HYG", "TIP", "EMB",
         "BWX", "MUB", "GOVT", "VGLT", "EDV", "TLH", "SGOV"]
REAL_ASSETS = ["GLD", "IAU", "SLV", "DBC", "GSG", "PDBC", "VNQ", "IYR", "RWX", "USO", "UUP"]
SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "XLRE", "XLC",
           "SMH", "IBB", "SOXX", "XBI", "ITA"]
LEVERAGED = ["SSO", "QLD", "UPRO", "TQQQ", "TMF", "UBT"]

# Mutual funds with longer histories, used to extend ETF series backwards.
PROXY_FUNDS = ["VFINX", "VUSTX", "VFITX", "VBMFX", "VEIEX", "VGTSX", "VTMGX", "VGSIX",
               "NAESX", "RYOCX", "VFISX", "VWEHX", "VWESX", "VIPSX", "FSPTX", "VGPMX",
               "VINEX", "FRESX", "PRPFX", "VWIGX", "FSELX", "VEURX", "VPACX"]

OTHER = ["XAUUSD.FOREX", "IRX.INDX", "GSPC.INDX", "NDX.INDX", "SPGSCITR.INDX"]

ALL = US_EQUITY + INTL_EQUITY + BONDS + REAL_ASSETS + SECTORS + LEVERAGED + PROXY_FUNDS + OTHER
