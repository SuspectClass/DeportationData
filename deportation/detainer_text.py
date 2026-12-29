"""What a detainer is, in the words every report that mentions detainers shares.

Summarized from the American Immigration Council fact sheet "Immigration Detainers: An Overview"
(published May 28, 2026).
"""
FACT_SHEET_URL = "https://www.americanimmigrationcouncil.org/fact-sheet/immigration-detainers-overview/"

# One sentence, for a report's introduction.
DETAINER_SENTENCE = (
    "An [immigration detainer]("
    f"{FACT_SHEET_URL}"
    ") is a request from ICE that a jail hold someone past their release time, or notify ICE before releasing them, so that ICE can take them into custody."
)

# A section of its own, placed after the introduction.
WHAT_IS_A_DETAINER = f"""## What is a Detainer?

An immigration detainer, sometimes called an "immigration hold," is a request from a federal immigration agency, usually U.S. Immigration and Customs Enforcement (ICE), to a jail or other law enforcement agency about a person that the jail or agency is holding and whom the federal agency believes can be deported. It asks the jail or agency to notify ICE before releasing the person, or to hold them for up to 48 hours past the time they would otherwise go free, so that ICE can take them into custody. A detainer is not a judge's order: ICE officers sign it, and although ICE policy requires probable cause and an accompanying administrative warrant, neither is reviewed by a neutral judge. Federal law does not require local agencies to comply, many limit when they will, and courts have found that holding people on detainers can in some circumstances violate state law or the Constitution. A detainer does not mean that a person has been convicted of a crime, is undocumented, or will be deported, and ICE has sometimes issued detainers in error, including against U.S. citizens. (Summarized from the American Immigration Council, [Immigration Detainers: An Overview]({FACT_SHEET_URL}).)"""
