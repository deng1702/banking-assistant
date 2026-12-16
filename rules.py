"""Paradigm 1: rule-based (AIML-style hand-written pattern rules)."""
import re

R = lambda p, w=1.0: (re.compile(p), w)
RULES = {
 "freeze_account": [R(r"\b(freeze|block|lock|suspend|deactivate|shut down)\b.*\baccount\b", 2.5), R(r"\bfreez\w+", 1.5), R(r"\bstop\b.*\baccount\b", 2.5)],
 "routing": [R(r"\brouting\b", 3)],
 "pin_change": [R(r"\bpin\b", 3), R(r"\b(change|reset|update|forgot|new)\b.*\bpin\b", 1)],
 "bill_due": [R(r"\b(due|owed)\b", 2), R(r"\bwhen\b.*\b(bill|payment|premium|rent)\b", 1.2), R(r"\bdue date\b", 1)],
 "pay_bill": [R(r"\bpay\b.*\b(bill|insurance|rent|utilit\w+|water|electric\w*|gas|phone|cable)\b", 3), R(r"\bpay my\b", 1)],
 "account_blocked": [R(r"\b(hold|blocked|frozen|locked|suspended)\b", 2), R(r"\bwhy\b.*\b(account)\b", 1.2), R(r"\bwhy is there a hold\b", 2)],
 "interest_rate": [R(r"\binterest\b", 3), R(r"\brate\b", 1)],
 "min_payment": [R(r"\b(minimum|least|smallest|lowest|min)\b", 2.5), R(r"\b(owe|pay)\b", 0.5)],
 "bill_balance": [R(r"\bhow much\b.*\b(bill|bills)\b", 3), R(r"\b(bill|bills)\b.*\bhow much\b", 3), R(r"\bbill\b.*\b(total|amount|balance)\b", 2.5), R(r"\b(owe|total|amount)\b.*\b(phone|cable|bill|water|electric\w*|repair|server|telephone)\b", 3.0)],
 "transfer": [R(r"\btransfer\w*", 3), R(r"\bmove\b.*\bfrom\b.*\bto\b", 2.5), R(r"\bsend\b.*\bfrom\b.*\bto\b", 2)],
 "order_checks": [R(r"\bcheckbooks?\b", 3), R(r"\bchecks\b", 2)],
 "balance": [R(r"\bbalance\b", 2), R(r"\bhow much (money )?(do i have|is in|is left)", 2.5), R(r"\b(savings|checking)\b", 0.7)],
 "spending_history": [R(r"\bspen[dt]\w*", 3), R(r"\bspending\b", 3)],
 "transactions": [R(r"\btransactions?\b", 3), R(r"\b(recent|last|latest)\b.*\b(charges?|purchases?|activity)\b", 2.5), R(r"\bcharged\b", 1.5)],
 "report_fraud": [R(r"\bfraud\w*", 3.5), R(r"\bunauthori[sz]ed\b", 3), R(r"\b(scam|stole|hacked|did not make|didn'?t make)\b", 2.5)],
 "replacement_card_duration": [R(r"\b(replace\w*|new card|another card)\b.*\b(how long|take|days|arrive|get here|time)\b", 3.5), R(r"\bhow long\b.*\b(new|replace\w*)\b.*\bcard\b", 3.5), R(r"\breplace\w*\b", 1.5), R(r"\b(time|duration|short|soon|quick\w*)\b.*\b(new|updated|replace\w*)\b.*\b(card|cc)\b|\b(new|updated)\b.*\b(card|cc)\b.*\b(arrive|takes?|before)\b", 4.0)],
 "expiration_date": [R(r"\bexpir\w+", 3.5)],
 "damaged_card": [R(r"\b(damaged?|broken|broke|cracked?|split|burn\w*|bent|snapped|demagnetiz\w*|scratch\w*|torn|chewed|melted|faded|worn)\b", 3), R(r"\bchip\b.*\b(not|isn'?t|doesn'?t)\b", 2.5), R(r"\bmagnetic strip\w*\b", 3), R(r"\b(ruined|destroyed|messed up|cut|mangled|unreadable)\b.*\bcard\b|\bcard\b.*\b(ruined|destroyed|messed up|cut|mangled)\b", 3.5)],
 "improve_credit_score": [R(r"\b(improve|raise|increase|boost|better|build|fix|up)\b.*\bcredit score\b", 4.5), R(r"\bcredit score\b.*\b(improve|raise|increase|boost|better|higher)\b", 4.5), R(r"\bcredit\b.*\b(improve|boost)\w*", 2), R(r"\bcredit score\b.*\b(help|repair|prevent|drop\w*|fix)\b|\b(help|repair|prevent|fix)\b.*\bcredit score\b", 5.0)],
 "report_lost_card": [R(r"\b(lost|stolen|missing|misplaced|can'?t find)\b.*\bcard\b", 3.5), R(r"\bcard\b.*\b(lost|stolen|missing|misplaced)\b", 3.5), R(r"\blost\b", 1.5)],
 "card_declined": [R(r"\bdeclin\w+", 3.5), R(r"\b(not|n'?t)\b.*\b(accepted?|approved?|work\w*|go through|went through)\b", 2.5), R(r"\b(rejected|refused|denied)\b", 2.5)],
 "credit_limit_change": [R(r"\b(increase|raise|higher|lower|bigger|more|up|change|boost)\b.*\blimit\b", 5.0), R(r"\blimit\b.*\b(increase|raise|go up|higher|change|bigger)\b", 5.0)],
 "apr": [R(r"\bapr\b", 4), R(r"\bannual percentage\b", 4)],
 "redeem_rewards": [R(r"\bredeem\w*", 3.5), R(r"\bcash (in|out)\b", 3), R(r"\b(use|spend|exchange|trade)\b.*\b(points|rewards|miles)\b", 3.5), R(r"\b(points|rewards|miles)\b.*\b(use|spend|exchange|redeem)\b", 3.5)],
 "credit_limit": [R(r"\b(credit|spending) limit\b", 3), R(r"\blimit\b", 1.5)],
 "rewards_balance": [R(r"\b(rewards?|points|miles)\b.*\b(balance|how many|how much|have|total|current|amount|worth|earned|accumulated)\b", 3.5), R(r"\bhow (many|much)\b.*\b(rewards?|points|miles)\b", 3.5), R(r"\b(rewards?|points|miles)\b", 1.5)],
 "application_status": [R(r"\bapplication\b", 2.5), R(r"\bapp\b", 2.0), R(r"\b(approved|processed|status)\b", 1.5), R(r"\bapplied\b", 2.5)],
 "credit_score": [R(r"\bcredit (score|rating|report)\b", 3), R(r"\bfico\b", 3), R(r"\bscore\b", 1)],
 "new_card": [R(r"\b(apply|applying|sign up|open|get|obtain|need)\b.*\b(new )?(credit |debit )?card\b", 2.5), R(r"\bnew (credit |debit )?card\b", 1.5), R(r"\bcard application\b", 1.0)],
 "international_fees": [R(r"\b(international|foreign|abroad|overseas|exchange)\b", 3), R(r"\btransaction fees?\b", 3), R(r"\bfees?\b", 1.5), R(r"\b(use|using) my card in\b|\bcharged\b.*\bin\b", 3.5)],
}
THRESHOLD = 2.4


class RuleBasedClassifier:
    name = "Rule-based"

    def fit(self, texts, labels):
        return self  # rules are hand-written, no training

    def _score(self, text):
        t = text.lower()
        best, bs = None, 0.0
        for intent, pats in RULES.items():
            s = sum(w for rx, w in pats if rx.search(t))
            if s > bs:
                best, bs = intent, s
        return best, bs

    def predict_conf(self, texts):
        out = []
        for t in texts:
            i, s = self._score(t)
            out.append((i, s / 6.0))  # pseudo-confidence in [0,1]
        return out

    default_threshold = THRESHOLD / 6.0

    def n_rules(self):
        return sum(len(v) for v in RULES.values())
