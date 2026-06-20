"""Compare old vs new blacklist to find the diff."""
import json

with open("artifacts/honeypot_blacklist.json", "r") as f:
    new_ids = set(json.load(f))

# The original 79 IDs from the previous run
old_ids = {"CAND_0001610","CAND_0003430","CAND_0003582","CAND_0005291","CAND_0007353","CAND_0007413","CAND_0008960","CAND_0010294","CAND_0010770","CAND_0013536","CAND_0016000","CAND_0018515","CAND_0019480","CAND_0024752","CAND_0025579","CAND_0033131","CAND_0033817","CAND_0033972","CAND_0035104","CAND_0036299","CAND_0036839","CAND_0037000","CAND_0037539","CAND_0038431","CAND_0039521","CAND_0039754","CAND_0040075","CAND_0040853","CAND_0042100","CAND_0042245","CAND_0042453","CAND_0043228","CAND_0043721","CAND_0044883","CAND_0046649","CAND_0046689","CAND_0048740","CAND_0052478","CAND_0053734","CAND_0055685","CAND_0055792","CAND_0055992","CAND_0056983","CAND_0057711","CAND_0060642","CAND_0061265","CAND_0061722","CAND_0063888","CAND_0064077","CAND_0064270","CAND_0065096","CAND_0065710","CAND_0065787","CAND_0066405","CAND_0068351","CAND_0070189","CAND_0070429","CAND_0071115","CAND_0072379","CAND_0073853","CAND_0074119","CAND_0076163","CAND_0076251","CAND_0077239","CAND_0077250","CAND_0078492","CAND_0084182","CAND_0086808","CAND_0090900","CAND_0091068","CAND_0091534","CAND_0093331","CAND_0093364","CAND_0093547","CAND_0095140","CAND_0095317","CAND_0095480","CAND_0095619","CAND_0096150"}

print(f"Old blacklist: {len(old_ids)}")
print(f"New blacklist: {len(new_ids)}")
print(f"In both: {len(old_ids & new_ids)}")

lost = old_ids - new_ids
gained = new_ids - old_ids

print(f"\nLOST from old (no longer caught): {len(lost)}")
for cid in sorted(lost):
    print(f"  {cid}")

print(f"\nGAINED (newly caught): {len(gained)}")
for cid in sorted(gained):
    print(f"  {cid}")
