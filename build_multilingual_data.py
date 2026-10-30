"""Generate data/multilingual_samples.csv  (SYNTHETIC - templates written by the project author).

Why synthetic?  No public labelled Hindi/Tamil/Hinglish SMS-scam corpus was available offline.
We therefore wrote 45 realistic Indian scenarios (20 scam + 25 genuine), many of them CONFUSABLE PAIRS (a genuine
bank alert and a fake one that copies it) in 5 languages/scripts:
English, Hinglish (romanised Hindi), Hindi (Devanagari), Tanglish (romanised Tamil), Tamil (script).
Every row records its `scenario`, so evaluation can hold out WHOLE scenarios (see src/data_loader.py)
and the numbers are not inflated by template leakage.

LIMITATION (state this in the viva): templates are author-written; Hindi/Tamil wording should be
validated by native speakers and the set should be replaced / extended with real collected messages.

Run:  python build_multilingual_data.py      (deterministic, seed 7)
"""
import random
import re

import pandas as pd

from src.config import DATA_DIR

rng = random.Random(7)
N_PER_TEMPLATE = 40

BANKS = ["SBI", "HDFC", "ICICI", "Axis", "PNB", "Kotak", "Canara", "Bank of Baroda"]
BANKS_HI = BANKS + ["एसबीआई", "पीएनबी"]
BANKS_TA = BANKS + ["ஸ்டேட் வங்கி", "இந்தியன் வங்கி"]
TELCOS = ["Jio", "Airtel", "Vi"]
WORDS = ["kyc", "verify", "update", "secure", "refund", "claim", "pay", "support", "login", "bonus"]
TLDS = ["xyz", "top", "tk", "click", "info", "icu", "online", "site", "link", "cc"]
BRANDS = ["sbi", "hdfc", "icici", "paytm", "phonepe", "indiapost", "jio", "airtel", "incometax", "aadhaar", "npci"]
SHORT = ["bit.ly", "tinyurl.com", "cutt.ly", "rb.gy", "t.co"]
AMTS = ["5,000", "9,999", "15,000", "25,000", "49,500", "1,00,000", "2,50,000", "25,00,000", "7,500", "3,000"]
SMALL = ["19", "29", "49", "75", "99", "125", "199"]
RECH = ["199", "239", "299", "349", "479", "666", "719"]
BAL = ["1,250.40", "8,430.55", "22,310.00", "540.75", "15,009.20", "3,876.10"]
DATES = ["12-11-26", "05-12-26", "28-11-26", "15-11-26", "30-11-26", "07-12-26"]
HOURS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "11"]
NAMES = ["Rahul", "Priya", "Karthik", "Anita", "Suresh", "Divya", "Arun", "Meena", "Vikram", "Sneha"]
VARY_HOUR = {"casual": "6", "reminder": "10", "meeting": "4"}
MONTHS = ["September", "October", "November", "March", "June"]
AMCS = ["CAMS", "KFintech", "SBI Mutual Fund", "HDFC Mutual Fund", "Nippon India Mutual Fund"]
CAMPS = ["Road Safety Week", "the Swachhata Pakhwada drive", "the National Voters' Day awareness drive",
         "the Digital Literacy campaign", "Fire Safety Week", "the Vigilance Awareness campaign"]
OFFICIAL = ["https://www.mygov.in", "https://www.incometax.gov.in", "https://www.epfindia.gov.in",
            "https://www.camsonline.com", "https://www.kfintech.com", "https://www.licindia.in",
            "https://uidai.gov.in", "https://www.india.gov.in", "https://www.sbi.co.in", "https://www.hdfcbank.com"]
MERCHANTS = ["AMAZON", "FLIPKART", "SWIGGY", "ZOMATO", "BIGBASKET", "RELIANCE SMART", "DMART", "MYNTRA", "IRCTC"]
ITEMS = ["iPhone 15", "Samsung TV", "laptop", "gold coin", "air conditioner", "sofa set", "bike", "washing machine"]
APPS = ["Swiggy", "Zomato", "PhonePe", "Paytm", "Flipkart", "Amazon", "Ola", "Uber", "DigiLocker", "Google Pay"]
SHOPS = ["Amazon", "Flipkart", "Meesho", "Myntra", "Ajio", "Nykaa"]
LOANAPPS = ["QuickRupee", "CashNow", "RupeeFast", "LoanTap Pro", "InstaCash"]
RELS_EN = ["Mom", "Papa", "Amma", "Appa", "Bhaiya", "Didi", "Anna", "Akka"]
RELS_HI = ["माँ", "पापा", "भैया", "दीदी"]
RELS_TA = ["அம்மா", "அப்பா", "அண்ணா", "அக்கா"]
UPI_HANDLES = ["ybl", "okaxis", "oksbi", "paytm", "ibl", "axl", "okhdfcbank"]
STATES = ["KA", "TN", "MH", "DL", "UP", "AP", "TS", "KL", "GJ", "WB"]
PREFIX = ["", "", "", "URGENT: ", "ALERT: ", "Important: ", "Notice: "]


def scam_link():
    k = rng.random()
    if k < 0.3:
        return f"{rng.choice(SHORT)}/{''.join(rng.choices('abcdefgh123456', k=6))}"
    if k < 0.55:
        return f"http://{rng.choice(BRANDS)}-{rng.choice(WORDS)}.{rng.choice(TLDS)}/{rng.choice(WORDS)}"
    if k < 0.75:
        return f"https://{rng.choice(WORDS)}-{rng.choice(BRANDS)}.{rng.choice(TLDS)}"
    return f"www.{rng.choice(BRANDS)}{rng.choice(WORDS)}.{rng.choice(TLDS)}/{rng.choice(WORDS)}"


def ham_link():
    return rng.choice(["amazon.in/orders", "flipkart.com/orders", "https://www.irctc.co.in",
                       "myjio.com", "https://paytm.com/bills"])


def phone():
    return str(rng.choice("6789")) + "".join(rng.choices("0123456789", k=9))


def tollfree():
    a = rng.choice(["1800", "1860"])
    b = "".join(rng.choices("0123456789", k=rng.choice([6, 7, 8])))
    sep = rng.choice(["", " ", "-"])
    return a + sep + (b[:3] + sep + b[3:] if sep else b)


def phone_fmt():
    p = phone()
    k = rng.random()
    return p if k < 0.6 else ("+91 " + p if k < 0.8 else p[:5] + " " + p[5:])


def masked():
    d = "".join(rng.choices("0123456789", k=4))
    return rng.choice([f"XXXXX{d}", f"XX{d}", f"X{d}", f"XXXXXXXX{d}", f"**{d}"])


def chat_link():
    return rng.choice([f"wa.me/91{phone()}", f"t.me/{rng.choice(['earn', 'vip', 'task', 'profit'])}_{rng.randint(10, 999)}",
                       f"https://chat.whatsapp.com/{''.join(rng.choices('ABCDEFGHJKLMNPQRSTabcdefgh23456789', k=10))}"])


def apk_link():
    return f"http://{rng.choice(['quickrupee', 'cashnow', 'loanfast', 'rupeego'])}.apk.{rng.choice(['site', 'link', 'online', 'top'])}"


def slots(lang):
    banks = {"hi": BANKS_HI, "ta": BANKS_TA}.get(lang, BANKS)
    return dict(
        bank=rng.choice(banks), telco=rng.choice(TELCOS), link=scam_link(), hlink=ham_link(),
        phone=phone(), amt=rng.choice(AMTS), fee=rng.choice(SMALL), rech=rng.choice(RECH),
        bal=rng.choice(BAL), date=rng.choice(DATES), code="".join(rng.choices("0123456789", k=rng.choice([4, 6]))),
        last4="".join(rng.choices("0123456789", k=4)), pnr="".join(rng.choices("0123456789", k=10)),
        mon=rng.choice(MONTHS), amc=rng.choice(AMCS), camp=rng.choice(CAMPS), olink=rng.choice(OFFICIAL),
        tollfree=tollfree(), mobile=phone_fmt(), mask=masked(), ref="".join(rng.choices("0123456789", k=12)),
        upi=f"{rng.choice(['pay', 'help', 'raj', 'priya', 'cash', 'amit', 'kumar'])}{rng.randint(1, 99)}@{rng.choice(UPI_HANDLES)}",
        merchant=rng.choice(MERCHANTS), item=rng.choice(ITEMS), app=rng.choice(APPS), app2=rng.choice(SHOPS),
        name=rng.choice(NAMES), loanapp=rng.choice(LOANAPPS), chat=chat_link(), apk=apk_link(),
        rel=rng.choice(RELS_EN), rel_hi=rng.choice(RELS_HI), rel_ta=rng.choice(RELS_TA),
        veh=f"{rng.choice(STATES)}{rng.randint(1, 60):02d}{rng.choice('ABCDEFGHJK')}{rng.choice('ABCDEFGHJK')}{rng.randint(1000, 9999)}",
    )


# scenario -> {lang: template}.   label is implied by SCAM / HAM dict.
SCAM = {
 "kyc": {
  "en": "Dear customer, your {bank} account will be blocked tonight. Update your KYC immediately: {link}",
  "hinglish": "Dear customer, aapka {bank} account aaj raat band ho jayega. Turant KYC update karo: {link}",
  "hi": "प्रिय ग्राहक, आपका {bank} खाता आज रात बंद हो जाएगा। तुरंत केवाईसी अपडेट करें: {link}",
  "tanglish": "Dear customer, ungal {bank} account inniki night block aagidum. Udane KYC update pannunga: {link}",
  "ta": "அன்புள்ள வாடிக்கையாளரே, உங்கள் {bank} கணக்கு இன்று இரவு முடக்கப்படும். உடனே KYC புதுப்பிக்கவும்: {link}"},
 "lottery": {
  "en": "Congratulations! You have won Rs {amt} in the KBC lucky draw. WhatsApp {phone} now to claim your prize.",
  "hinglish": "Badhai ho! Aapne KBC lucky draw mein Rs {amt} jeeta hai. Inaam paane ke liye {phone} par WhatsApp karo.",
  "hi": "बधाई हो! आपने केबीसी लकी ड्रॉ में ₹{amt} जीते हैं। इनाम पाने के लिए {phone} पर व्हाट्सऐप करें।",
  "tanglish": "Vazhthukkal! KBC lucky draw la neenga Rs {amt} jeichiruken. Parisu vaanga {phone} number ku WhatsApp pannunga.",
  "ta": "வாழ்த்துக்கள்! KBC அதிர்ஷ்ட குலுக்கலில் நீங்கள் ₹{amt} வென்றுள்ளீர்கள். பரிசைப் பெற {phone} எண்ணுக்கு வாட்ஸ்அப் செய்யவும்."},
 "parcel": {
  "en": "Your parcel is held at customs. Pay the Rs {fee} fee now: {link} or it will be returned to sender.",
  "hinglish": "Aapka parcel customs mein ruka hai. Rs {fee} fee abhi bharo: {link} warna parcel wapas bhej diya jayega.",
  "hi": "आपका पार्सल कस्टम में रुका है। ₹{fee} शुल्क अभी जमा करें: {link} वरना पार्सल लौटा दिया जाएगा।",
  "tanglish": "Ungal parcel customs la nirthi vechirukanga. Rs {fee} fee udane kattunga: {link} illa na parcel thirumbi anuppiduvanga.",
  "ta": "உங்கள் பார்சல் சுங்கத்துறையில் நிறுத்தப்பட்டுள்ளது. ₹{fee} கட்டணத்தை உடனே செலுத்துங்கள்: {link} இல்லையெனில் பார்சல் திருப்பி அனுப்பப்படும்."},
 "electricity": {
  "en": "Your electricity connection will be disconnected tonight at 9:30 pm due to a pending bill. Contact {phone} immediately.",
  "hinglish": "Aapka bijli connection aaj raat 9:30 baje kat jayega kyunki pichla bill pending hai. Abhi sampark karo {phone}.",
  "hi": "आपका बिजली कनेक्शन आज रात 9:30 बजे काट दिया जाएगा क्योंकि पिछला बिल बकाया है। अभी संपर्क करें {phone}।",
  "tanglish": "Pending bill nala ungal current connection inniki night 9.30 ku cut aagum. Udane contact pannunga {phone}.",
  "ta": "நிலுவை கட்டணம் காரணமாக உங்கள் மின் இணைப்பு இன்று இரவு 9.30 மணிக்கு துண்டிக்கப்படும். உடனே தொடர்பு கொள்ளவும் {phone}."},
 "job": {
  "en": "Work from home part time job! Earn Rs {amt} daily by just liking videos. WhatsApp {phone} now.",
  "hinglish": "Ghar baithe part time job! Roz Rs {amt} kamao, sirf videos like karni hain. Abhi WhatsApp karo {phone}.",
  "hi": "घर बैठे पार्ट टाइम जॉब! रोज़ ₹{amt} कमाएं। अभी व्हाट्सऐप करें {phone}।",
  "tanglish": "Veetula irundhe part time job! Daily Rs {amt} sambathinga. Ippove WhatsApp pannunga {phone}.",
  "ta": "வீட்டிலிருந்தே பகுதி நேர வேலை! தினமும் ₹{amt} சம்பாதியுங்கள். இப்போதே வாட்ஸ்அப் செய்யுங்கள் {phone}."},
 "upi_refund": {
  "en": "Your UPI refund of Rs {amt} is pending. Click this link and enter your PIN to receive the money: {link}",
  "hinglish": "Aapka UPI refund Rs {amt} pending hai. Paisa paane ke liye is link par click karke PIN daalo: {link}",
  "hi": "आपका यूपीआई रिफंड ₹{amt} लंबित है। पैसे पाने के लिए इस लिंक पर क्लिक करके पिन दर्ज करें: {link}",
  "tanglish": "Ungal UPI refund Rs {amt} pending irukku. Panam vaanga indha link click panni PIN podunga: {link}",
  "ta": "உங்கள் UPI பணத்திருப்பம் ₹{amt} நிலுவையில் உள்ளது. பணம் பெற இந்த இணைப்பை கிளிக் செய்து PIN உள்ளிடவும்: {link}"},
 "loan": {
  "en": "Pre-approved loan of Rs {amt} with no documents. Apply now at {link} and get money instantly.",
  "hinglish": "Pre-approved loan Rs {amt} bina documents ke. Abhi apply karo {link} aur turant paisa pao.",
  "hi": "बिना दस्तावेज़ के ₹{amt} का प्री-अप्रूव्ड लोन। अभी आवेदन करें {link} और तुरंत पैसे पाएं।",
  "tanglish": "Pre-approved loan Rs {amt} documents illama. Ippove apply pannunga {link} udane kaasu kidaikum.",
  "ta": "ஆவணங்கள் இல்லாமல் ₹{amt} முன் அனுமதிக்கப்பட்ட கடன். இப்போதே விண்ணப்பிக்கவும் {link} உடனே பணம் பெறுங்கள்."},
 # ---- scenarios held out for testing (see data_loader.HELD_OUT_SCENARIOS)
 "sim_block": {
  "en": "Your {telco} SIM will be blocked within 24 hours. Verify your Aadhaar at {link} to keep your number active.",
  "hinglish": "Aapka {telco} SIM 24 ghante mein band ho jayega. Aadhaar verify karne ke liye {link} par jao.",
  "hi": "आपका सिम 24 घंटे में बंद हो जाएगा। आधार सत्यापित करने के लिए {link} पर जाएं।",
  "tanglish": "Ungal {telco} SIM 24 hours la block aagum. Aadhaar verify panna {link} ku ponga.",
  "ta": "உங்கள் சிம் 24 மணி நேரத்தில் முடக்கப்படும். ஆதாரை சரிபார்க்க {link} க்கு செல்லவும்."},
 "tax_refund": {
  "en": "Income Tax Dept: your refund of Rs {amt} is approved. Update your bank details at {link} to receive it.",
  "hinglish": "Income Tax Dept: Aapka Rs {amt} ka refund approve ho gaya hai. Bank details update karo: {link}",
  "hi": "आयकर विभाग: आपका ₹{amt} का रिफंड स्वीकृत हुआ है। बैंक विवरण अपडेट करें: {link}",
  "tanglish": "Income tax refund Rs {amt} approve aagiduchu. Bank details update pannunga: {link}",
  "ta": "வருமான வரித்துறை: உங்கள் ₹{amt} பணத்திருப்பம் அங்கீகரிக்கப்பட்டுள்ளது. வங்கி விவரங்களைப் புதுப்பிக்கவும்: {link}"},
 "digital_arrest": {
  "en": "Police notice: illegal items were found in a parcel in your name. Call {phone} immediately or you will be arrested.",
  "hinglish": "Police notice: Aapke naam ke parcel mein illegal saman mila hai. Turant {phone} par sampark karo warna giraftari hogi.",
  "hi": "पुलिस नोटिस: आपके नाम के पार्सल में अवैध सामान मिला है। तुरंत {phone} पर संपर्क करें वरना गिरफ्तारी होगी।",
  "tanglish": "Police notice: ungal peru la irukura parcel la illegal porutkal kidaichirukku. Udane {phone} ku contact pannunga illa na arrest pannuvom.",
  "ta": "காவல்துறை அறிவிப்பு: உங்கள் பெயரில் உள்ள பார்சலில் சட்டவிரோத பொருட்கள் கண்டுபிடிக்கப்பட்டுள்ளன. உடனே {phone} ஐ அழைக்கவும் இல்லையெனில் கைது செய்யப்படுவீர்கள்."},
}

HAM = {
 "otp": {
  "en": "{code} is your {bank} OTP. Do not share it with anyone. Valid for 10 minutes.",
  "hinglish": "{code} aapka {bank} OTP hai. Ise kisi ke saath share na karein. 10 minute tak valid.",
  "hi": "{code} आपका {bank} ओटीपी है। इसे किसी के साथ साझा न करें। 10 मिनट के लिए मान्य।",
  "tanglish": "{code} ungal {bank} OTP. Yaarukum share panna vendam. 10 nimisham valid.",
  "ta": "{code} உங்கள் {bank} OTP ஆகும். இதை யாருடனும் பகிர வேண்டாம். 10 நிமிடங்கள் செல்லுபடியாகும்."},
 "debit": {
  "en": "Rs {amt} debited from your {bank} A/c XX{last4} on {date}. Avl Bal Rs {bal}.",
  "hinglish": "Rs {amt} aapke {bank} A/c XX{last4} se {date} ko debit hue. Balance Rs {bal}.",
  "hi": "आपके {bank} खाते XX{last4} से {date} को ₹{amt} डेबिट हुए। शेष राशि ₹{bal}।",
  "tanglish": "Ungal {bank} A/c XX{last4} la irundhu Rs {amt} debit aagiduchu. Balance Rs {bal}.",
  "ta": "உங்கள் {bank} கணக்கு XX{last4} இல் இருந்து ₹{amt} பற்று வைக்கப்பட்டது. மீதி ₹{bal}."},
 "casual": {
  "en": "Hey, let's meet tomorrow at 6 pm at home. Mom has cooked dinner for everyone.",
  "hinglish": "Bhai kal shaam 6 baje milte hain, ghar pe aa jana. Mummy ne khana banaya hai.",
  "hi": "भाई कल शाम 6 बजे मिलते हैं, घर आ जाना। माँ ने खाना बनाया है।",
  "tanglish": "Anna naalaiku evening 6 mani ku meet pannalam, veetuku vaa. Amma saapadu senjirukanga.",
  "ta": "அண்ணா நாளை மாலை 6 மணிக்கு சந்திக்கலாம், வீட்டுக்கு வா. அம்மா சாப்பாடு செய்திருக்கிறார்."},
 "delivery": {
  "en": "Your Amazon order will be delivered by tomorrow. Track it at {hlink}. The delivery agent will call you.",
  "hinglish": "Aapka Amazon order kal tak deliver ho jayega. Track karein: {hlink}. Delivery agent aapko call karega.",
  "hi": "आपका अमेज़न ऑर्डर कल तक डिलीवर हो जाएगा। ट्रैक करें: {hlink}। डिलीवरी एजेंट आपको कॉल करेगा।",
  "tanglish": "Ungal Amazon order naalaiku deliver aagum. Track panna: {hlink}. Delivery person ungala call pannuvaanga.",
  "ta": "உங்கள் அமேசான் ஆர்டர் நாளைக்குள் டெலிவரி செய்யப்படும். டிராக் செய்ய: {hlink}. டெலிவரி நபர் உங்களை அழைப்பார்."},
 "reminder": {
  "en": "Reminder: you have a doctor appointment tomorrow at 10 am. Please arrive on time.",
  "hinglish": "Reminder: Kal subah 10 baje aapka doctor appointment hai. Kripya samay par aayein.",
  "hi": "अनुस्मारक: कल सुबह 10 बजे आपकी डॉक्टर से अपॉइंटमेंट है। कृपया समय पर पहुंचें।",
  "tanglish": "Reminder: naalaiku morning 10 mani ku doctor appointment irukku. Time ku vanga.",
  "ta": "நினைவூட்டல்: நாளை காலை 10 மணிக்கு உங்களுக்கு மருத்துவர் சந்திப்பு உள்ளது. தயவுசெய்து நேரத்தில் வரவும்."},
 # ---- held-out genuine scenarios
 "recharge": {
  "en": "Your {telco} recharge of Rs {rech} was successful. Validity 28 days. Thank you.",
  "hinglish": "Aapka {telco} recharge Rs {rech} safal raha. Validity 28 din. Dhanyavad.",
  "hi": "आपका {telco} रिचार्ज ₹{rech} सफल रहा। वैधता 28 दिन। धन्यवाद।",
  "tanglish": "Ungal {telco} recharge Rs {rech} success aagiduchu. Validity 28 days. Nandri.",
  "ta": "உங்கள் {telco} ரீசார்ஜ் ₹{rech} வெற்றிகரமாக முடிந்தது. செல்லுபடி 28 நாட்கள். நன்றி."},
 "bill": {
  "en": "Your electricity bill of Rs {amt} is generated, due date {date}. You can pay through the official app.",
  "hinglish": "Aapka bijli bill Rs {amt} generate hua hai, due date {date}. Aap official app se pay kar sakte hain.",
  "hi": "आपका बिजली बिल ₹{amt} जनरेट हुआ है, अंतिम तिथि {date}। आप आधिकारिक ऐप से भुगतान कर सकते हैं।",
  "tanglish": "Ungal current bill Rs {amt} generate aagiduchu, due date {date}. Official app la pay pannalam.",
  "ta": "உங்கள் மின் கட்டணம் ₹{amt} உருவாக்கப்பட்டுள்ளது, கடைசி தேதி {date}. அதிகாரப்பூர்வ செயலி மூலம் செலுத்தலாம்."},
 "meeting": {
  "en": "Meeting shifted to 4 pm. Please come to conference room B. Agenda has been mailed.",
  "hinglish": "Meeting 4 baje shift ho gayi hai. Conference room B mein aana. Agenda mail kar diya hai.",
  "hi": "मीटिंग 4 बजे कर दी गई है। कॉन्फ्रेंस रूम बी में आना। एजेंडा मेल कर दिया है।",
  "tanglish": "Meeting 4 mani ku maathiyachu. Conference room B ku vanga. Agenda mail panniten.",
  "ta": "கூட்டம் 4 மணிக்கு மாற்றப்பட்டுள்ளது. கான்ஃபரன்ஸ் அறை B-க்கு வரவும். நிகழ்ச்சி நிரல் மெயிலில் அனுப்பப்பட்டுள்ளது."},
}

# ---------------------------------------------------------------- more scenarios (diversity)
SCAM["otp_ask"] = {
  "en": "Dear customer, this is the {bank} security team. Your card will be blocked. Share the OTP you just received to cancel the request.",
  "hinglish": "{bank} security team: Aapka card block hone wala hai. Request cancel karne ke liye abhi aaya hua OTP hume bhejo.",
  "hi": "{bank} सुरक्षा टीम: आपका कार्ड ब्लॉक होने वाला है। अनुरोध रद्द करने के लिए अभी आया हुआ ओटीपी हमें भेजें।",
  "tanglish": "{bank} security team: Ungal card block aaga pogudhu. Request cancel panna ippo vandha OTP engalukku anuppunga.",
  "ta": "{bank} பாதுகாப்பு குழு: உங்கள் கார்டு முடக்கப்பட உள்ளது. கோரிக்கையை ரத்து செய்ய இப்போது வந்த OTP ஐ எங்களுக்கு அனுப்புங்கள்."}
SCAM["investment"] = {
  "en": "Join our VIP stock tips group and earn 300% guaranteed returns in 7 days. Limited seats! WhatsApp {phone} now.",
  "hinglish": "Humare VIP stock tips group se judo aur 7 din mein 300% guaranteed return kamao. Seats limited hain! Abhi WhatsApp karo {phone}.",
  "hi": "हमारे वीआईपी स्टॉक टिप्स ग्रुप से जुड़ें और 7 दिन में 300% गारंटीड रिटर्न कमाएं। सीटें सीमित हैं! अभी व्हाट्सऐप करें {phone}।",
  "tanglish": "Engal VIP stock tips group la serunga, 7 naalil 300% guaranteed return sambathinga. Seats kammi! Ippove WhatsApp pannunga {phone}.",
  "ta": "எங்கள் VIP பங்குச்சந்தை குழுவில் சேருங்கள், 7 நாட்களில் 300% உறுதியான வருமானம் பெறுங்கள். இடங்கள் குறைவு! இப்போதே வாட்ஸ்அப் செய்யுங்கள் {phone}."}

HAM["salary"] = {
  "en": "Rs {amt} credited to your {bank} A/c XX{last4} on {date}. Salary credit. Avl Bal Rs {bal}.",
  "hinglish": "Rs {amt} aapke {bank} A/c XX{last4} mein {date} ko credit hue. Salary credit. Balance Rs {bal}.",
  "hi": "आपके {bank} खाते XX{last4} में {date} को ₹{amt} जमा हुए। वेतन जमा। शेष राशि ₹{bal}।",
  "tanglish": "Ungal {bank} A/c XX{last4} la {date} anniku Rs {amt} credit aagiduchu. Salary credit. Balance Rs {bal}.",
  "ta": "உங்கள் {bank} கணக்கு XX{last4} இல் {date} அன்று ₹{amt} வரவு வைக்கப்பட்டது. சம்பள வரவு. மீதி ₹{bal}."}
HAM["festival"] = {
  "en": "Wishing you and your family a very happy Diwali. May this festival bring joy and prosperity to your home.",
  "hinglish": "Aapko aur aapke parivar ko Diwali ki bahut bahut shubhkamnayein. Yeh tyohaar aapke ghar mein khushiyan laye.",
  "hi": "आपको और आपके परिवार को दीपावली की हार्दिक शुभकामनाएं। यह त्योहार आपके घर में खुशियां लाए।",
  "tanglish": "Ungalukkum ungal kudumbathirkum iniya Deepavali vazhthukkal. Intha pandigai ungal veetil magizhchi tharattum.",
  "ta": "உங்களுக்கும் உங்கள் குடும்பத்தினருக்கும் இனிய தீபாவளி நல்வாழ்த்துக்கள். இந்த பண்டிகை உங்கள் வீட்டில் மகிழ்ச்சியைத் தரட்டும்."}
HAM["train"] = {
  "en": "PNR {pnr}: Your IRCTC ticket is confirmed. The train departs on {date} at 6:40 am. Have a happy journey.",
  "hinglish": "PNR {pnr}: Aapka IRCTC ticket confirm ho gaya hai. Train {date} ko subah 6:40 baje chalegi. Shubh yatra.",
  "hi": "PNR {pnr}: आपका आईआरसीटीसी टिकट कन्फर्म हो गया है। ट्रेन {date} को सुबह 6:40 बजे रवाना होगी। शुभ यात्रा।",
  "tanglish": "PNR {pnr}: Ungal IRCTC ticket confirm aagiduchu. Train {date} anniku kaalai 6:40 ku kilambum. Iniya payanam.",
  "ta": "PNR {pnr}: உங்கள் IRCTC டிக்கெட் உறுதி செய்யப்பட்டது. ரயில் {date} அன்று காலை 6:40 மணிக்கு புறப்படும். இனிய பயணம்."}
HAM["school"] = {
  "en": "Dear parents, the school will remain closed tomorrow due to heavy rain. Classes will resume on Monday as usual.",
  "hinglish": "Pyare mata-pita, bhaari barish ke kaaran kal school band rahega. Kaksha Monday se normal chalegi.",
  "hi": "प्रिय अभिभावक, भारी बारिश के कारण कल विद्यालय बंद रहेगा। कक्षाएं सोमवार से सामान्य रूप से चलेंगी।",
  "tanglish": "Anbulla petrorgale, kanamazhai kaaranamaga naalai palli vidumurai. Vaguppugal thingal kizhamai muthal vazhakkam pol nadakkum.",
  "ta": "அன்புள்ள பெற்றோர்களே, கனமழை காரணமாக நாளை பள்ளி விடுமுறை. வகுப்புகள் திங்கள்கிழமை முதல் வழக்கம்போல் நடைபெறும்."}
HAM["emi"] = {
  "en": "Reminder: your {bank} loan EMI of Rs {amt} is due on {date}. Please keep sufficient balance in your account. Ignore if already paid.",
  "hinglish": "Reminder: Aapki {bank} loan EMI Rs {amt} {date} ko due hai. Kripya account mein paryapt balance rakhein. Pehle se bhar diya ho to ignore karein.",
  "hi": "अनुस्मारक: आपकी {bank} ऋण किस्त ₹{amt} {date} को देय है। कृपया खाते में पर्याप्त शेष राशि रखें। यदि भुगतान हो चुका है तो अनदेखा करें।",
  "tanglish": "Reminder: Ungal {bank} loan EMI Rs {amt} {date} anniku due. Account la podhumana balance vaikkavum. Already kattiyirundha ignore pannunga.",
  "ta": "நினைவூட்டல்: உங்கள் {bank} கடன் தவணை ₹{amt} {date} அன்று செலுத்த வேண்டும். கணக்கில் போதுமான இருப்பு வைக்கவும். ஏற்கனவே செலுத்தியிருந்தால் புறக்கணிக்கவும்."}
HAM["gas"] = {
  "en": "Your LPG cylinder refill has been booked and will be delivered within 2 days. Booking ID {code}.",
  "hinglish": "Aapka LPG cylinder refill book ho gaya hai aur 2 din mein deliver hoga. Booking ID {code}.",
  "hi": "आपका एलपीजी सिलेंडर रिफिल बुक हो गया है और 2 दिन में पहुंचाया जाएगा। बुकिंग आईडी {code}।",
  "tanglish": "Ungal LPG cylinder refill book aagiduchu, 2 naalil deliver aagum. Booking ID {code}.",
  "ta": "உங்கள் எல்பிஜி சிலிண்டர் முன்பதிவு செய்யப்பட்டது, 2 நாட்களில் டெலிவரி செய்யப்படும். முன்பதிவு எண் {code}."}

# ---- official notices from AMCs, government bodies, insurers (formal tone + legitimate link) -----------------
# Added after a real genuine message ("Dear Investor ... we request you ... take the e-pledge at <gov link>") was
# wrongly flagged: the earlier genuine templates were all short alerts, so the model learned "formal + link = scam".
# policy_renewal and epf_update are held out (src/data_loader.py) to test generalisation to unseen notice types.
HAM["mf_statement"] = {
  "en": "Dear Investor, your mutual fund account statement for {mon} is now available. You may view it at {olink}. This message is sent on behalf of {amc}.",
  "hinglish": "Pyare niveshak, aapka {mon} ka mutual fund account statement ab available hai. Aap ise {olink} par dekh sakte hain. Yeh message {amc} ki taraf se bheja gaya hai.",
  "hi": "प्रिय निवेशक, आपका {mon} माह का म्यूचुअल फंड खाता विवरण अब उपलब्ध है। आप इसे {olink} पर देख सकते हैं। यह संदेश {amc} की ओर से भेजा गया है।",
  "tanglish": "Anbulla mudhalitaalarey, ungal {mon} madha mutual fund statement ippo kidaikkum. Neengal adhai {olink} il paarkkalaam. Indha message {amc} saarbaaga anuppappattadhu.",
  "ta": "அன்புள்ள முதலீட்டாளரே, உங்கள் {mon} மாத மியூச்சுவல் ஃபண்ட் கணக்கு அறிக்கை இப்போது கிடைக்கிறது. நீங்கள் அதை {olink} இல் பார்க்கலாம். இந்த செய்தி {amc} சார்பாக அனுப்பப்பட்டது."}
HAM["awareness"] = {
  "en": "Dear customer, we request you to take part in {camp}. Kindly take the online pledge at {olink}. Thank you for your support.",
  "hinglish": "Pyare grahak, hum aapse {camp} mein bhaag lene ka anurodh karte hain. Kripya {olink} par online pledge lein. Aapke sahyog ke liye dhanyavaad.",
  "hi": "प्रिय ग्राहक, हम आपसे {camp} में भाग लेने का अनुरोध करते हैं। कृपया {olink} पर ऑनलाइन प्रतिज्ञा लें। आपके सहयोग के लिए धन्यवाद।",
  "tanglish": "Anbulla vaadikkaiyaalarey, {camp} il pangu perumaaru ungalai kettukkolgirom. Dayavuseidhu {olink} il online uruthimozhi edungal. Ungal aadharavukku nandri.",
  "ta": "அன்புள்ள வாடிக்கையாளரே, {camp} இல் பங்கேற்குமாறு உங்களை கேட்டுக்கொள்கிறோம். தயவுசெய்து {olink} இல் இணைய உறுதிமொழி எடுக்கவும். உங்கள் ஆதரவுக்கு நன்றி."}
HAM["tax_ack"] = {
  "en": "Your income tax return for AY 2026-27 has been e-verified successfully. Acknowledgement number {pnr}. Details are available at {olink}.",
  "hinglish": "Aapka AY 2026-27 ka income tax return safaltapoorvak e-verify ho gaya hai. Acknowledgement number {pnr}. Vivaran {olink} par uplabdh hai.",
  "hi": "आपका आकलन वर्ष 2026-27 का आयकर रिटर्न सफलतापूर्वक ई-सत्यापित हो गया है। पावती संख्या {pnr}। विवरण {olink} पर उपलब्ध है।",
  "tanglish": "Ungal AY 2026-27 income tax return vetrigaramaaga e-verify aagiduchu. Acknowledgement number {pnr}. Vivarangal {olink} il kidaikkum.",
  "ta": "உங்கள் AY 2026-27 வருமான வரி கணக்கு வெற்றிகரமாக மின்-சரிபார்க்கப்பட்டது. ஒப்புகை எண் {pnr}. விவரங்கள் {olink} இல் கிடைக்கும்."}
HAM["policy_renewal"] = {
  "en": "Dear policyholder, the premium of Rs {amt} for your policy is due on {date}. You may pay online at {olink} or at any branch. Please ignore if already paid.",
  "hinglish": "Pyare policyholder, aapki policy ka Rs {amt} ka premium {date} ko due hai. Aap {olink} par online ya kisi bhi branch mein bhar sakte hain. Pehle se bhar diya ho to ignore karein.",
  "hi": "प्रिय पॉलिसीधारक, आपकी पॉलिसी का ₹{amt} का प्रीमियम {date} को देय है। आप इसे {olink} पर ऑनलाइन या किसी भी शाखा में जमा कर सकते हैं। यदि भुगतान हो चुका है तो अनदेखा करें।",
  "tanglish": "Anbulla policyholder, ungal policy premium Rs {amt} {date} anniku due. Neengal {olink} il online-aagavo entha branch-ilum seluthalaam. Already seluthiyirundhaal ignore pannungal.",
  "ta": "அன்புள்ள பாலிசிதாரரே, உங்கள் பாலிசியின் ₹{amt} பிரீமியம் {date} அன்று செலுத்த வேண்டும். நீங்கள் {olink} இல் இணையத்தில் அல்லது எந்த கிளையிலும் செலுத்தலாம். ஏற்கனவே செலுத்தியிருந்தால் புறக்கணிக்கவும்."}
HAM["epf_update"] = {
  "en": "Dear member, your EPF passbook has been updated with the contribution for {mon}. You can check your balance at {olink} using your UAN.",
  "hinglish": "Pyare sadasya, aapki EPF passbook mein {mon} ka yogdaan update ho gaya hai. Aap apni UAN se {olink} par balance dekh sakte hain.",
  "hi": "प्रिय सदस्य, आपकी ईपीएफ पासबुक में {mon} का अंशदान अपडेट हो गया है। आप अपने यूएएन से {olink} पर शेष राशि देख सकते हैं।",
  "tanglish": "Anbulla uruppinarey, ungal EPF passbook il {mon} madha panguthogai update aagiduchu. Ungal UAN payanpaduthi {olink} il balance paarkkalaam.",
  "ta": "அன்புள்ள உறுப்பினரே, உங்கள் EPF பாஸ்புக்கில் {mon} மாத பங்களிப்பு புதுப்பிக்கப்பட்டது. உங்கள் UAN மூலம் {olink} இல் இருப்பைப் பார்க்கலாம்."}


# ---- v3: CONFUSABLE PAIRS. Genuine bank alerts look a lot like fake ones; what differs is the detail a careful
# reader checks: a toll-free number vs a private mobile, a masked account number, "never share" vs "tell me".
# Written after reviewing the challenge-set errors (so challenge scores after this change are optimistic).
HAM["txn_alert"] = {
  "en": ["Your A/c {mask} is debited for Rs {amt} on {date} (UPI Ref {ref}). Not you? Call {tollfree}.",
         "Rs {amt} debited from A/c {mask} towards UPI/{ref} on {date}. If not initiated by you, report on {tollfree} immediately.",
         "Txn of Rs {amt} done on {bank} Card {mask} at {merchant} on {date}. Not you? Call {tollfree} to block the card.",
         "A/c {mask} credited with Rs {amt} on {date} by UPI Ref {ref}. Avl Bal Rs {bal}. Not you? Call {tollfree}.",
         "Dear Customer, your A/c {mask} has been debited with Rs {amt} on {date} via UPI (Ref No {ref}). If this was not you, call {tollfree} to block your card immediately.",
         "Dear Customer, Rs {amt} has been credited to your A/c {mask} on {date} by NEFT. Ref {ref}. -{bank}"],
  "hinglish": "{bank}: A/c {mask} se Rs {amt} ka UPI payment hua (Ref {ref}). Aapne nahi kiya? Turant {tollfree} par shikayat karein.",
  "hi": "{bank}: खाता {mask} से {date} को ₹{amt} का यूपीआई भुगतान हुआ (संदर्भ {ref})। आपने नहीं किया? तुरंत {tollfree} पर शिकायत करें।",
  "tanglish": "{bank}: A/c {mask} il irundhu Rs {amt} UPI payment aagiyirukku (Ref {ref}). Neenga pannala na udane {tollfree} ku pugaar sollunga.",
  "ta": "{bank}: கணக்கு {mask} இலிருந்து {date} அன்று ₹{amt} UPI பணம் செலுத்தப்பட்டது (குறிப்பு {ref}). நீங்கள் செய்யவில்லை என்றால் உடனே {tollfree} இல் புகார் செய்யவும்."}
HAM["card_used"] = {
  "en": "Your {bank} Debit Card ending {last4} was used for Rs {amt} at {merchant} on {date}. Not used by you? Call toll-free {tollfree}.",
  "hinglish": "Aapka {bank} debit card {last4} {merchant} par Rs {amt} ke liye {date} ko use hua. Aapne nahi kiya to toll free {tollfree} par call karein.",
  "hi": "आपका {bank} डेबिट कार्ड {last4} {date} को {merchant} पर ₹{amt} के लिए उपयोग हुआ। यदि आपने नहीं किया तो टोल फ्री {tollfree} पर कॉल करें।",
  "tanglish": "Ungal {bank} debit card {last4} {date} anniku {merchant} il Rs {amt} ku use aagiyirukku. Neenga illai na toll free {tollfree} ku call pannunga.",
  "ta": "உங்கள் {bank} டெபிட் கார்டு {last4} {date} அன்று {merchant} இல் ₹{amt} க்கு பயன்படுத்தப்பட்டது. நீங்கள் இல்லை என்றால் கட்டணமில்லா எண் {tollfree} ஐ அழைக்கவும்."}
HAM["fraud_awareness"] = {
  "en": ["Stay alert: {bank} will never call or message you for your OTP, PIN or CVV. Report fraud on 1930 or https://cybercrime.gov.in",
         "Never share your card details, OTP or UPI PIN with anyone claiming to be from {bank}. Report suspicious calls to 1930."],
  "hinglish": "Fraud calls se savdhan rahein! {bank} kabhi bhi aapka OTP, PIN ya CVV nahi maangta. Shikayat 1930 par karein.",
  "hi": "धोखाधड़ी वाले कॉल से सावधान रहें! {bank} कभी भी आपका ओटीपी, पिन या सीवीवी नहीं मांगता। शिकायत 1930 पर करें।",
  "tanglish": "Mosadi calls ku jaakiradhai! {bank} eppodhum ungal OTP, PIN, CVV kekkadhu. Pugaar 1930 ku sollunga.",
  "ta": "மோசடி அழைப்புகளில் கவனமாக இருங்கள்! {bank} ஒருபோதும் உங்கள் OTP, PIN அல்லது CVV கேட்காது. புகாருக்கு 1930 ஐ அழைக்கவும்."}
HAM["branch_kyc"] = {
  "en": "KYC reminder: please update your KYC at any {bank} branch with original ID proof. {bank} does not send KYC links by SMS.",
  "hinglish": "KYC reminder: original ID proof ke saath kisi bhi {bank} branch mein KYC update karayein. {bank} SMS par KYC link nahi bhejta.",
  "hi": "केवाईसी अनुस्मारक: मूल पहचान पत्र के साथ किसी भी {bank} शाखा में अपना केवाईसी अपडेट कराएं। {bank} एसएमएस पर केवाईसी लिंक नहीं भेजता।",
  "tanglish": "KYC ninaivootal: original ID proof udan endha {bank} branch-ilum KYC update pannunga. {bank} SMS il KYC link anuppadhu.",
  "ta": "KYC நினைவூட்டல்: அசல் அடையாள அட்டையுடன் எந்த {bank} கிளையிலும் KYC புதுப்பிக்கவும். {bank} SMS இல் KYC இணைப்பு அனுப்புவதில்லை."}
HAM["app_otp"] = {
  "en": ["{code} is your verification code for {app}. Do not share this code with anyone.",
         "{code} is the OTP for your payment of Rs {amt} at {merchant}. Valid for 10 mins. Never share it. -{bank}"],
  "hinglish": "{app} verification code {code} hai. Yeh code kisi ke saath share na karein.",
  "hi": "{app} के लिए आपका सत्यापन कोड {code} है। यह कोड किसी के साथ साझा न करें।",
  "tanglish": "{app} verification code {code}. Indha code ah yaarukkum share pannadheenga.",
  "ta": "{app} க்கான உங்கள் சரிபார்ப்பு குறியீடு {code}. இந்த குறியீட்டை யாருடனும் பகிர வேண்டாம்."}
HAM["delivery_agent"] = {
  "en": "Out for delivery: your {app2} package arrives today. Delivery agent {name} ({mobile}) will call before arriving. Delivery OTP {code}.",
  "hinglish": "Aapka {app2} parcel aaj aayega. Delivery agent {name} ({mobile}) aane se pehle call karenge. Delivery OTP {code}.",
  "hi": "आपका {app2} पार्सल आज पहुंचेगा। डिलीवरी एजेंट {name} ({mobile}) आने से पहले कॉल करेंगे। डिलीवरी ओटीपी {code}।",
  "tanglish": "Ungal {app2} parcel innaiku varum. Delivery agent {name} ({mobile}) varuvadharku munbu call pannuvaar. Delivery OTP {code}.",
  "ta": "உங்கள் {app2} பார்சல் இன்று வரும். டெலிவரி முகவர் {name} ({mobile}) வருவதற்கு முன் அழைப்பார். டெலிவரி OTP {code}."}

SCAM["fake_debit"] = {
  "en": ["A payment of Rs {amt} for a {item} was made from your {bank} account. If you did not authorise it, contact our fraud desk on {mobile} right away to reverse it.",
         "Rs {amt} withdrawn from your {bank} account. Did not do this? Reverse it at {link} within 30 minutes.",
         "Dear customer, Rs {amt} has been deducted for your {item} order. To cancel, speak to our refund officer at {mobile} now.",
         "Dear Customer, Rs {amt} has been debited from your account. If this was not you, click {link} immediately to block your card."],
  "hinglish": "Aapke {bank} account se Rs {amt} {item} kharidne ke liye kat gaye hain. Cancel karne ke liye hamare officer ko abhi {mobile} par call karein.",
  "hi": "आपके {bank} खाते से {item} खरीद के लिए ₹{amt} कट गए हैं। रद्द करने के लिए अभी हमारे अधिकारी को {mobile} पर कॉल करें।",
  "tanglish": "Ungal {bank} account la irundhu {item} vaanga Rs {amt} edukkappattadhu. Cancel panna ippove engal officer ku {mobile} il call pannunga.",
  "ta": "உங்கள் {bank} கணக்கிலிருந்து {item} வாங்க ₹{amt} எடுக்கப்பட்டது. ரத்து செய்ய இப்போதே எங்கள் அதிகாரியை {mobile} இல் அழைக்கவும்."}
SCAM["card_upgrade"] = {
  "en": ["Good morning sir, this is {name} from the {bank} card department. To activate your new card limit, kindly read out the OTP sent to your mobile.",
         "Sir, your {bank} reward cashback is ready. Please forward the 6-digit code you just got so we can credit it."],
  "hinglish": "Namaste, {bank} card vibhag se {name} bol raha hoon. Naya limit chalu karne ke liye mobile par aaya OTP padh kar sunaiye.",
  "hi": "नमस्ते, {bank} कार्ड विभाग से {name} बोल रहा हूँ। नई लिमिट चालू करने के लिए मोबाइल पर आया ओटीपी पढ़कर बताइए।",
  "tanglish": "Vanakkam, {bank} card department la irundhu {name} pesuren. Pudhu limit activate panna mobile ku vandha OTP ah padichu sollunga.",
  "ta": "வணக்கம், {bank} கார்டு பிரிவிலிருந்து {name} பேசுகிறேன். புதிய வரம்பை இயக்க மொபைலுக்கு வந்த OTP ஐ படித்துச் சொல்லுங்கள்."}
SCAM["family_emergency"] = {
  "en": "{rel}, I lost my phone, this is a friend's number. Stuck at the hospital and need Rs {amt} urgently. Send to {upi} please, I'll return it tomorrow.",
  "hinglish": "{rel}, mera phone kho gaya, yeh dost ka number hai. Hospital mein phansa hoon, turant Rs {amt} chahiye. {upi} par bhej do please.",
  "hi": "{rel_hi}, मेरा फोन खो गया, यह दोस्त का नंबर है। अस्पताल में फंसा हूँ, तुरंत ₹{amt} चाहिए। {upi} पर भेज दो।",
  "tanglish": "{rel}, en phone tholanjiduchu, idhu friend number. Hospital la maatikitten, avasarama Rs {amt} venum. {upi} ku anuppunga please.",
  "ta": "{rel_ta}, என் போன் தொலைந்துவிட்டது, இது நண்பரின் எண். மருத்துவமனையில் சிக்கியுள்ளேன், அவசரமாக ₹{amt} வேண்டும். {upi} க்கு அனுப்புங்கள்."}
SCAM["pin_receive"] = {
  "en": "Saw your {item} ad. I'll pay the full amount now through a QR code; scan it and type your UPI PIN so the Rs {amt} comes to your account.",
  "hinglish": "Aapka {item} ka ad dekha. Poora payment QR code se bhej raha hoon, scan karke UPI PIN daalo to Rs {amt} aapke account mein aa jayega.",
  "hi": "आपका {item} का विज्ञापन देखा। पूरा भुगतान क्यूआर कोड से भेज रहा हूँ, स्कैन करके यूपीआई पिन डालें तो ₹{amt} आपके खाते में आ जाएंगे।",
  "tanglish": "Ungal {item} ad paarthen. Full amount QR code la anuppuren, scan panni UPI PIN pottaa Rs {amt} ungal account ku varum.",
  "ta": "உங்கள் {item} விளம்பரத்தைப் பார்த்தேன். முழு தொகையை QR குறியீட்டில் அனுப்புகிறேன், ஸ்கேன் செய்து UPI PIN உள்ளிட்டால் ₹{amt} உங்கள் கணக்கிற்கு வரும்."}
SCAM["rewards_expiry"] = {
  "en": "Dear {bank} cardholder, reward points worth Rs {amt} are about to lapse. Convert them to cash today at {link}",
  "hinglish": "{bank} cardholder, aapke Rs {amt} ke reward points aaj lapse ho jayenge. Abhi cash mein badlein: {link}",
  "hi": "प्रिय {bank} कार्डधारक, आपके ₹{amt} के रिवॉर्ड पॉइंट आज समाप्त हो जाएंगे। अभी नकद में बदलें: {link}",
  "tanglish": "{bank} cardholder, ungal Rs {amt} reward points innaiku lapse aagum. Ippove cash ah maathunga: {link}",
  "ta": "அன்புள்ள {bank} கார்டுதாரரே, உங்கள் ₹{amt} மதிப்புள்ள ரிவார்டு புள்ளிகள் இன்று காலாவதியாகும். இப்போதே பணமாக மாற்றுங்கள்: {link}"}
SCAM["challan"] = {
  "en": "e-Challan notice: vehicle {veh} fined Rs {fee}0 for overspeeding. Pay within 24 hours or your licence will be suspended: {link}",
  "hinglish": "e-Challan: gaadi {veh} par overspeeding ka Rs {fee}0 fine hai. 24 ghante mein pay karein warna licence suspend hoga: {link}",
  "hi": "ई-चालान: वाहन {veh} पर तेज गति के लिए ₹{fee}0 का जुर्माना है। 24 घंटे में भुगतान करें वरना लाइसेंस निलंबित होगा: {link}",
  "tanglish": "e-Challan: vandi {veh} ku overspeeding ku Rs {fee}0 abaradham. 24 mani nerathil pay pannunga illa na licence suspend aagum: {link}",
  "ta": "இ-சலான்: வாகனம் {veh} க்கு அதிவேகத்திற்காக ₹{fee}0 அபராதம். 24 மணி நேரத்தில் செலுத்தவும் இல்லையெனில் உரிமம் இடைநீக்கம் செய்யப்படும்: {link}"}
SCAM["apk_loan"] = {
  "en": "Loan sanctioned: Rs {amt}. Install {loanapp} ({apk}) and finish verification to get the funds today.",
  "hinglish": "Loan manzoor: Rs {amt}. Aaj hi paise ke liye {loanapp} ({apk}) install karke verification poora karein.",
  "hi": "लोन स्वीकृत: ₹{amt}। आज ही पैसे पाने के लिए {loanapp} ({apk}) इंस्टॉल करके सत्यापन पूरा करें।",
  "tanglish": "Loan sanction aagiduchu: Rs {amt}. Innaike panam pera {loanapp} ({apk}) install panni verification mudinga.",
  "ta": "கடன் அனுமதிக்கப்பட்டது: ₹{amt}. இன்றே பணம் பெற {loanapp} ({apk}) நிறுவி சரிபார்ப்பை முடிக்கவும்."}
SCAM["task_scam"] = {
  "en": "Earn commission by rating products online. Recharge your task wallet with Rs {fee}0 to unlock VIP tasks. Details: {chat}",
  "hinglish": "Online products rate karke commission kamao. VIP tasks ke liye task wallet mein Rs {fee}0 recharge karo. Details: {chat}",
  "hi": "ऑनलाइन उत्पादों को रेटिंग देकर कमीशन कमाएं। वीआईपी टास्क के लिए वॉलेट में ₹{fee}0 रिचार्ज करें। जानकारी: {chat}",
  "tanglish": "Online products ku rating koduthu commission sambathinga. VIP tasks ku wallet la Rs {fee}0 recharge pannunga. Details: {chat}",
  "ta": "ஆன்லைனில் பொருட்களுக்கு மதிப்பீடு கொடுத்து கமிஷன் சம்பாதியுங்கள். VIP பணிகளுக்கு வாலெட்டில் ₹{fee}0 ரீசார்ஜ் செய்யுங்கள். விவரம்: {chat}"}

# scenarios that look like they come from a bank / company: both labels get a random sender tag
BANKISH = {"txn_alert", "card_used", "fraud_awareness", "branch_kyc", "app_otp", "debit", "salary", "emi", "otp",
           "fake_debit", "card_upgrade", "rewards_expiry", "kyc", "upi_refund", "otp_ask", "loan"}


def build():
    rows = []
    for label, table in (("spam", SCAM), ("ham", HAM)):
        for scenario, by_lang in table.items():
            for lang, tpls in by_lang.items():
                for _ in range(N_PER_TEMPLATE):
                    t = rng.choice(tpls) if isinstance(tpls, list) else tpls
                    if scenario in VARY_HOUR:                       # vary hour + add a first name
                        t = t.replace(f" {VARY_HOUR[scenario]} ", f" {rng.choice(HOURS)} ")
                        t = f"{rng.choice(NAMES)}, " + t
                    # --- de-confound: scams are not always link-bearing, genuine messages sometimes are
                    if label == "spam" and "{link}" in t and rng.random() < 0.35:
                        t = re.sub(r"[:]?\s*\{link\}", "", t)            # link-free scam variant
                    msg = t.format(**slots(lang))
                    if label == "ham" and "{hlink}" not in t and rng.random() < 0.30:
                        msg += " " + ham_link()                          # genuine message WITH a link
                    if label == "ham" and rng.random() < 0.25:
                        msg += " " + rng.choice(["Call", "Helpline:", "Ph:"]) + " " + phone()  # ...or a phone number
                    if lang in ("en", "hinglish", "tanglish"):
                        if "Rs " in msg and rng.random() < 0.5:                  # Rs / Rs. / INR / rupee sign
                            msg = msg.replace("Rs ", rng.choice(["Rs.", "INR ", "\u20b9", "Rs. "]))
                        if scenario in BANKISH and rng.random() < 0.35:          # sender tag on BOTH labels
                            msg += " -" + rng.choice(BANKS)
                    pre = rng.choice(PREFIX)
                    if pre and lang in ("en", "hinglish", "tanglish"):   # keep native-script text clean
                        msg = pre + msg
                    if rng.random() < 0.15:
                        msg = msg.upper() if lang in ("en", "hinglish", "tanglish") else msg
                    rows.append({"label": label, "message": msg, "source": f"ml_{lang}", "lang": lang,
                                 "scenario": scenario, "template_id": f"{scenario}_{lang}"})
    df = pd.DataFrame(rows).drop_duplicates(subset="message").reset_index(drop=True)
    df.to_csv(DATA_DIR / "multilingual_samples.csv", index=False, encoding="utf-8")
    print(df.groupby(["lang", "label"]).size().unstack())
    print("rows", len(df), "| scenarios", df.scenario.nunique(),
          f"({df[df.label == 'spam'].scenario.nunique()} scam, {df[df.label == 'ham'].scenario.nunique()} genuine)")


if __name__ == "__main__":
    build()
