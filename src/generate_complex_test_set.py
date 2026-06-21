"""
Generates a 100-query "complex" stress-test set for the 30-intent banking
classifier. Each query is a harder, more naturalistic paraphrase of its
intent than the relatively templated banking77 training examples --
indirect phrasing, multi-clause sentences, slang, typos, or implicit
references -- so it probes generalization rather than memorization.

Run this once to produce data/complex_test_set.csv, then point
evaluate_complex_test.py at it.
"""
import os
import csv

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
OUT_PATH = os.path.join(PROJECT_ROOT, "data", "complex_test_set.csv")

# label_name -> list of complex/hard paraphrase queries.
# 30 labels x ~3-4 queries each = 100 total.
COMPLEX_QUERIES = {
    "activate_my_card": [
        "Just got my new card in the mail, how do I get it switched on?",
        "It's been sitting here a week, what do I need to do before it actually works?",
        "Can you walk me through turning this thing on so I can use it at the store?",
        "Got the envelope today, what's the first step before I can swipe it anywhere?",
    ],
    "card_arrival": [
        "It's been almost three weeks and still nothing showed up, should I be worried?",
        "I moved recently, would that be why my replacement hasn't turned up yet?",
        "Any idea on the typical wait before a new one shows up at my door?",
    ],
    "card_linking": [
        "I've got it physically but the app still won't let me use it, what's missing?",
        "How do I get this new piece of plastic actually tied to my account?",
        "It says 'not linked' on my dashboard, how do I fix that?",
    ],
    "lost_or_stolen_card": [
        "Someone grabbed my bag with my wallet inside, what should I do right now?",
        "I think it fell out of my pocket somewhere on the train this morning.",
        "Can't find it anywhere, I'm worried someone's already using it.",
        "Left it at a restaurant and by the time I went back it was gone.",
    ],
    "pending_transfer": [
        "Sent money to my landlord two days ago and it's still just sitting there.",
        "Why hasn't the transfer I made gone through to the other account yet?",
        "It still shows as processing, is that normal or should I be concerned?",
    ],
    "declined_cash_withdrawal": [
        "Tried to take out cash at the corner ATM and it just kicked the card back out.",
        "Machine wouldn't give me my money even though I know there's enough in there.",
        "Got an error pulling cash out earlier, no idea why it failed.",
        "ATM ate my request and spat the card back with no cash dispensed.",
    ],
    "wrong_exchange_rate_for_cash_withdrawal": [
        "The amount that got taken out overseas doesn't match what the bank's website says the rate should be.",
        "I feel like I got a worse conversion than I should have pulling out euros yesterday.",
        "The rate applied to my withdrawal abroad seems way off from the market rate.",
    ],
    "beneficiary_not_allowed": [
        "It won't let me send anything to my brother's account, says something's blocked.",
        "Tried adding a new payee and got rejected for some reason.",
        "Keeps refusing the person I'm trying to pay, what's going on there?",
    ],
    "top_up_reverted": [
        "I added funds yesterday but now the balance looks like it never happened.",
        "My top-up just disappeared from my balance after a few hours.",
        "Money I loaded onto the account got bounced back somehow.",
    ],
    "supported_cards_and_currencies": [
        "Does this work with my Amex, or only Visa and Mastercard?",
        "Can I keep money in here in more than one currency at once?",
        "Which kinds of cards can I actually link to top up my balance?",
    ],
    "card_not_working": [
        "Tried it at three different shops today and it keeps getting rejected.",
        "Terminal just says 'declined' every time, but I've got plenty of funds.",
        "It's not swiping or tapping properly anywhere I go.",
        "Nothing works with this card today, chip, tap, or swipe, all rejected.",
    ],
    "pending_top_up": [
        "Loaded money on this morning and it's still not showing in my balance.",
        "Top-up has been stuck on processing for a while now.",
        "Why hasn't the cash I added actually hit my account yet?",
    ],
    "declined_transfer": [
        "Tried wiring money to a friend and it just got rejected outright.",
        "My transfer attempt failed, no explanation given.",
        "It won't let the payment go through to the other person's bank.",
    ],
    "reverted_card_payment": [
        "I bought something online and now the charge has vanished and the money's back.",
        "A purchase I made got refunded without me asking for it.",
        "Why did this payment just reverse itself a day later?",
    ],
    "automatic_top_up": [
        "Is there a way to have it refill itself whenever the balance gets low?",
        "Can I set this up so I never have to manually add funds again?",
        "I want my balance topped up automatically instead of doing it by hand.",
    ],
    "balance_not_updated_after_bank_transfer": [
        "Moved money in from my other bank yesterday but the number on screen hasn't changed.",
        "The transfer cleared on my other bank's side, but it's not reflected here.",
        "I sent funds over and the balance still looks exactly the same as before.",
    ],
    "card_payment_fee_charged": [
        "Why did a random small charge show up right after I paid for coffee?",
        "There's an extra amount tacked onto my purchase that I wasn't expecting.",
        "Got hit with some kind of surcharge just for using the card.",
    ],
    "cash_withdrawal_charge": [
        "Why am I being charged extra just for taking out cash at an ATM?",
        "There's a fee on my statement tied to pulling money out, what's that about?",
        "Didn't realize withdrawing cash would cost me anything extra.",
    ],
    "change_pin": [
        "Forgot what I set it to and want to pick something new.",
        "How do I go about resetting my four digit code?",
        "I'd like to swap my current PIN for a different one.",
    ],
    "compromised_card": [
        "I think someone's been using my card without me knowing.",
        "There are charges on here I definitely didn't make myself.",
        "Pretty sure my card details got leaked somewhere online.",
        "I used my card on a sketchy website and now I'm worried it's been cloned.",
    ],
    "contactless_not_working": [
        "Tapping it on the reader just doesn't do anything anymore.",
        "The tap-to-pay feature stopped working out of nowhere.",
        "It used to work with a quick tap, now I have to insert it every time.",
    ],
    "country_support": [
        "Will this still work for me once I move abroad for a year?",
        "Is this card usable if I'm traveling somewhere outside my home country?",
        "Does your service operate in the place I'm relocating to?",
    ],
    "declined_card_payment": [
        "Tried to pay for groceries and it just wouldn't go through.",
        "Card got rejected at checkout even though I should have funds.",
        "Payment failed at the till for no obvious reason.",
        "Cashier said my card was declined, even though I just checked my balance.",
    ],
    "exchange_rate": [
        "What is my money worth in other countries?",
        "How do you figure out the conversion when I spend in a different currency?",
        "What rate are you using when I buy something priced in dollars?",
        "If I pay in euros, what's the markup compared to the official rate today?",
    ],
    "failed_transfer": [
        "Tried to move funds to another account and it just didn't go through at all.",
        "My transfer attempt errored out partway through.",
        "Money never left my account, the transfer seems to have failed.",
    ],
    "fiat_currency_support": [
        "Can I actually hold regular government-issued money in here, not crypto?",
        "Does this only deal with digital coins or normal currency too?",
        "I just want to keep normal cash balances, is that supported?",
    ],
    "order_physical_card": [
        "I only have the virtual one, how do I get an actual plastic card mailed to me?",
        "Can I request a real card instead of just using the app version?",
        "How do I go about getting a tangible card sent to my address?",
        "Is there a way to upgrade from the digital-only card to something I can hold?",
    ],
    "passcode_forgotten": [
        "Completely blanked on my login code and can't get into the app.",
        "I can't remember the passcode I set up for the account.",
        "Locked out because I forgot the code I use to sign in.",
    ],
    "pin_blocked": [
        "Put in the wrong number too many times and now it's locked me out.",
        "My card stopped accepting my PIN after a few failed tries.",
        "It says my PIN is blocked after entering it incorrectly a bunch of times.",
        "After three bad attempts at the ATM it just froze the card on me.",
    ],
    "request_refund": [
        "I want my money back for something I bought that never showed up.",
        "Can you help me get reimbursed for a charge that wasn't right?",
        "How do I ask for a refund on a payment I'd like reversed?",
        "The item never arrived, so I'd like that payment sent back to me.",
    ],
}


def main():
    rows = []
    for label_name, queries in COMPLEX_QUERIES.items():
        for text in queries:
            rows.append({"text": text, "label_name": label_name})

    total = len(rows)
    print(f"Generated {total} complex queries across {len(COMPLEX_QUERIES)} labels.")
    if total != 100:
        print(f"Note: target was 100 queries, got {total}. Adjust COMPLEX_QUERIES counts if you need exactly 100.")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label_name"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved to {OUT_PATH}")


if __name__ == "__main__":
    main()