"""Text that more than one report prints.

A passage belongs here when two or more reports print it in the same words and it is not a finding of any one of them;
a report's own claims stay in its notebook, which names each passage it takes from here.
The detainer definitions are summarized from the American Immigration Council fact sheet
"Immigration Detainers: An Overview" (published May 28, 2026).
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


# Answers that more than one report's "Frequently asked questions" gives.
BOOKED_IS_NOT_DEPORTED_FAQ = (
    "**Does “booked into detention” mean the person was deported?** No. `Booked into Detention` is ICE's record that it took custody of the person on the detainer. What happens afterward, such as removal, release on bond or another outcome, is recorded separately."
)
OAKLAND_COUNTS_DIFFER_FAQ = (
    "**Why do Oakland County numbers differ between reports?** Each report counts something different. The Oakland County report counts detainer requests sent to the Oakland County Jail, and arrests whose recorded city is in Oakland County. The report “Oakland County and the detention network analysis” counts arrests whose recorded location names the Oakland County Jail. The Oakland vs. Washtenaw report counts detainer requests to every compared local agency in Oakland County, including city police departments. These counts should not be added together or compared directly."
)
OUTCOMES_FAQ = (
    """**What do the recorded outcomes mean?** The [DDP ICE codebook](https://deportationdata.org/docs/ice/codebook.html) describes `Detainer Lift Reason` as the “reason detainer lifted.” The field records ICE's disposition; DDP cautions that it does not by itself establish local agency policy or action. The [DDP release notes](https://deportationdata.org/news/2026-09-08-detainers-release.html) say `Booked into Detention` indicates ICE took custody of the person, and `Detainer Declined by LEA` indicates the local agency did not comply with the detainer. The [DDP FAQ](https://deportationdata.org/docs/ice.html) notes that a blank may mean the person remains in criminal custody, the detainer was not honored, or ICE has not yet updated the record. This report groups the reasons as follows:"""
)
CRIMINALITY_FAQ = (
    """**What does the criminality classification show?** Criminality is the classification ICE recorded when it prepared the request, not an independent finding of this report."""
)
