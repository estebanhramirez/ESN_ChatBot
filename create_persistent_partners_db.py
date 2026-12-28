# ==========================================================================================================
# Imports
# ==========================================================================================================

import json

import numpy as np


from langchain_chroma import Chroma
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer



# ==========================================================================================================
# Global Constants
# ==========================================================================================================

ESN_PARTNERSHIPS = [
    {
        "provider": "Campus Bikes",
        "category": "Transport",
        "description": "Campus Bikes is a 'bicycle as a service' company; members receive a fully functional bicycle for their own use for a monthly subscription fee.",
        "the_deal": "Receive 10 percent discount on the rental period, by showing your physical ESNcard at the store.",
        "how_to": [
            "Visit Campus Bikes website.",
            "Reserve and pay for the bike at the regular rate.",
            "Show your ESNcard when picking up the bike. The 10 percent discount is being registered.",
            "Upon correct return of the bicycle, the discount will be automatically refunded together with the deposit."
        ],
        "valid_from": "27th April 2026",
        "valid_until": "1th July 2027",
        "terms_and_conditions": "Discounts only apply to valid ESNcard holders (valid ESNcards are valid for 12 months since the date displayed in the card). The card has to be presented physically.",
        "link_to": "https://campusbikes.nl/"
    },
    {
        "provider": "House of Barbers",
        "category": "Services",
        "description": "With over 8 years of experience, it was time to create something of our own. Welcome to House of Barbers. A team of three passionate barbers, bringing together precision, quality and personal service. Expect premium grooming, great vibes and an atmosphere that makes every visit an experience.",
        "the_deal": "Receive a 7 EUR discount in cash transactions and 5 EUR discount when paying with card, by showing your physical ESNcard at the store.",
        "how_to": [
            "Go to the Knipklok website: https://knipklok.nl/",
            "Search for 'House of Barbers'.",
            "Select the type of haircut you want to book",
            "When entering your personal details for the reservation, include the keyword 'Student', after your name.",
            "Receive 7 EUR discount when paying with cash and 5 EUR discount when paying with card."
        ],
        "valid_from": "14th December 2026",
        "valid_until": "14th December 2027",
        "terms_and_conditions": "Discounts only apply to valid ESNcard holders (valid ESNcards are valid for 12 months since the date displayed in the card). The card has to be presented physically.",
        "link_to": "https://houseofbarbersenschede.nl/"
    },
    {
        "provider": "TheQuickSport",
        "category": "Sports",
        "description": "TheQuickSport helps you find and join pickup team sports near you, or host your own game: volleyball, football, basketball, padel and more, in the Netherlands and across the German border. No club needed. Our partners are Rigtersbleek, ESN Twente, Sportaal Enschede, Saxion University of Applied Sciences and Vasata.",
        "the_deal": "Receive a 10 percent discount on jointly and independently organized events, by entering your ESNcard number into your personal digital wallet in TheQuickSport.",
        "how_to": [
            "Create an account in the TheQuickSport's website: https://thequicksport.com/signup",
            "Sign in with your username in the TheQuickSport's website (https://thequicksport.com/login)",
            "Go to the 'Top-up' section, next to 'Profile' (https://thequicksport.com/wallet)",
            "Go to the bottom of the wallet page.",
            "Click option 'ESNcard', next to 'Activate Promocode'. Then, insert your ESNcard details."
        ],
        "valid_from": "16th October 2026",
        "valid_until": "16th October 2027",
        "terms_and_conditions": "Discounts only apply to valid ESNcard holders (valid ESNcards are valid for 12 months since the date displayed in the card).",
        "link_to": "https://thequicksport.com/"
    },
    {
        "provider": "StayScout",
        "category": "Housing",
        "description": "Stay Scout is a housing finder company; members receive access to an online tool to find housing in the Netherlands for weekly and monthly subscription fees.",
        "the_deal": "Receive 10 percent discount on your first subscription in StayScout's website, with a discount code provided by ESN Twente in its newsletter.",
        "how_to": [
            "Receive your discount code throught ESN Twente's newsletter.",
            "Create an account in StayScout's website: https://usestayscout.com/",
            "Log-in with your account in StayScout (https://usestayscout.com/auth/login).",
            "Set your preferences in the dashboard and proceed to activate your bot (https://usestayscout.com/dashboard).",
            "Select your subscription and continue to payment (https://usestayscout.com/subscription)",
            "Click the button 'Add promotion code', under the Subtotal amount.",
            "Insert the discount code provided by ESN Twente."
        ],
        "valid_from": "5th May 2026",
        "valid_until": "1th July 2027",
        "terms_and_conditions": "Discounts only apply to valid ESNcard holders (valid ESNcards are valid for 12 months since the date displayed in the card)",
        "link_to": "https://usestayscout.com/"
    },
    {
        "provider": "Picasso Events",
        "category": "Events",
        "description": "Picasso Events is an event organizer founded by students and organizes parties for students throughout the Netherlands.",
        "the_deal": "Receive specific discounts announced before the date of the party. Discount are not pre-defined.",
        "how_to": [
            "Follow ESN Twente's Social Networks",
            "Stay tuned to ESN Twente's social networks",
            "Check ESN Twente's social networks periodically for the announced discounts."
        ],
        "valid_from": "31th August 2026",
        "valid_until": "31th August 2027",
        "terms_and_conditions": "Discounts only apply to valid ESNcard holders (valid ESNcards are valid for 12 months since the date displayed in the card)",
        "link_to": "https://www.instagram.com/picassoevents_nl/"
    },
    {
        "provider": "Orbi",
        "category": "Events",
        "description": "Orbi helps students discover events, join organizations, and explore opportunities. We give the people behind campus life tools to sell tickets, manage memberships, and keep their communities informed. More than 300,000 students have joined Orbi, with active student organizations in ten countries.",
        "the_deal": "",
        "how_to": [],
        "valid_from": "18th November 2026",
        "valid_until": "18th November 2027",
        "terms_and_conditions": "Discounts only apply to valid ESNcard holders (valid ESNcards are valid for 12 months since the date displayed in the card)",
        "link_to": "https://orbi.io/organizations/esn-twente.K6vjPg2E2Xsc8Y8g"
    },
    {
        "provider": "Yes-Trips",
        "category": "Travel",
        "description": "Yes-Trips organizes trips for ESN sections and students. Yes-Trips organises trips to events and destinations everyone must see at least once in their lives such as Oktoberfest, King’s Day, Carnival or various beautiful cities.",
        "the_deal": "ESNcard holders enjoy: Discounted access to amazing trips and events. Free goodies to enhance your experience. Exclusive upgrades such as breakfast or drinks. Unforgettable experiences with fellow international students.",
        "how_to": [
            "Visit Yes-Trips website and choose your trip.",
            "Register with your ESNcard to unlock discounts and freebies.",
            "Enjoy your trip and all the extras included for ESNcard holders."
        ],
        "valid_from": "Trips are available year-round. Check Yes-Trips website for upcoming events and destinations.",
        "valid_until": "31th August 2027",
        "terms_and_conditions": "Yes-Trips organizes trips for ESN sections and students. Yes-Trips organises trips to events and destinations everyone must see at least once in their lives such as Oktoberfest, King’s Day, Carnival or various beautiful cities.",
        "link_to": "https://esncard.org/yes-trips"
    },
    {
        "provider": "Perlego",
        "category": "Services",
        "description": "Get a 15 percent discount on 600,000 eTextbooks whenever you need them",
        "the_deal": "ESNcard holders receive a 15 percent discount on Perlego subscriptions. Once you're signed up, you can: Highlight and annotate: Keep track of what's important and add your notes directly in the eBook. Cite in a second: Generate bibliographies quickly, no more struggling with references. Read anytime, anywhere: No waiting lists, late fees, or limits on what you can read. Use all your devices: Access your books on your phone, tablet, or laptop. This discount is exclusive to ESNcard holders and is visible only after registration.",
        "how_to": [
            "Go to Perlego website and register with your ESNcard.",
            "Your 15 percent discount will be applied automatically.",
            "Start browsing by course, subject, or topic to find the books you need."
        ],
        "valid_from": "Your ESNcard discount is available all year round, so you can access your reading whenever you need it.",
        "valid_until": "",
        "terms_and_conditions": "Perlego is your digital online library with more than 600,000 academic, professional, and non-fiction eBooks. Instead of buying expensive books, you can access everything you need for your studies in one place. With your ESNcard, you get unlimited access to all your essential textbooks for less than the price of a single book. Whether it's for your courses or personal learning, Perlego helps you study smarter and more efficiently.",
        "link_to": "https://esncard.org/perlego"
    },
    {
        "provider": "Eurosender",
        "category": "Services",
        "description": "Ship packages and luggage around Europe, with 10 percent off.",
        "the_deal": "ESNcard holders enjoy: 'ERASMUS20' for 10 percent discount on Standard - Flexi, Standard, Priority and Priority Express service orders, with minimum value of 10,99€. 'ERASMUSVAN' for 15€ discount on Van or Pallet orders Free basic insurance included in every shipment. Door-to-door deliveries for maximum convenience. Instant shipping quotes with no hidden costs. Global reach: ship to almost any country in the world. Express shipping if you need your items delivered quickly. You can send a wide range of items, including: suitcases, clothes, musical instruments, sports equipment, furniture, and household appliances. Check Eurosender guides for tips on packing your belongings before shipping.",
        "how_to": [
            "Go to the Eurosender website for ESNcard holders: https://www.eurosender.com/en/shipping-esn-globally",
            "Choose the countries you are shipping from and to.",
            "Select the delivery service: Packages for parcels and luggage, or Van Delivery for relocations.",
            "Enter your shipping details and payment method.",
            "Apply the ESN promo code to get 10 percent off your order."
        ],
        "valid_from": "",
        "valid_until": "",
        "terms_and_conditions": "Eurosender is a reliable shipping service that helps students and travellers send luggage, packages, and even complete relocations across Europe and worldwide. With collaborations with multiple international courier companies, Eurosender ensures you always find the right shipping service for your needs. As an ESNcard holder, you get 10 percent off door-to-door shipping. Eurosender makes moving or sending belongings abroad simple, affordable, and stress-free, helping over 500,000 students organise their moves. With free basic insurance included and options for urgent deliveries, your items are in safe hands from start to finish.",
        "link_to": "https://esncard.org/eurosender"
    },
    {
        "provider": "LENOVO the Netherlands",
        "category": "Shopping",
        "description": "Lenovo is a global technology leader renowned for engineering some of the world's most reliable, high-performance devices. From the iconic, durable ThinkPad business laptops to cutting-edge tech accessories and powerful monitors. Through our exclusive partnership, ESN members across Spain, Italy, Portugal, the Netherlands, and Belgium can now unlock premium education store pricing.",
        "the_deal": "ESNcard holders enjoy: Accesories, services & Motorola: 20%. Think Products: 15%. Rest of the catalog: 10%. Special exclusive discounts on ThinkPad L13 (Only in the NL): ThinkPad L13 Clam AMD G4 from €699 with 36 percent off ThinkPad L13 Yoga AMD G4 from €799 with 33 percent off ThinkPad L13 Gen 4 bundle from €709, including laptop + sleeve + Bluetooth mouse Selected models are also ready to ship, with limited stock available!",
        "how_to": [
            "Grab your discount link HERE: https://www.lenovo.com/nl/nl/?orgRef=https%253A%252F%252Fesncard.org%252F&clickid=zUxQzzX8ixyZREwR490x60stUkrRizUv21vJWk0&irgwc=1&afsrc=1&Program=3787&pid=1439729&cid=nl:affiliate:k90lfe",
            "Create an account using your university email address.",
            "Browse the Student Page (indicated at the top of the Lenovo website).",
            "Select your products and add them to your cart.",
            "Proceed to checkout and enjoy auto-applied discounts ranging from 3% to 20%! The ESN discount will be added on top of the student discount at checkout."
        ],
        "valid_from": "",
        "valid_until": "",
        "terms_and_conditions": "The promo link is valid at any time of the year, as long as the purchase is performed directly through the official Lenovo Educational Store of the listed countries via ESNcard.org, ensuring you always have affordable access to the ultimate academic tech setup.",
        "link_to": "https://esncard.org/discount/lenovo-netherlands"
    },
    {
        "provider": "Stasher",
        "category": "Services",
        "description": "Stasher is the world's first luggage storage network, helping students and travellers store their suitcases safely while exploring new cities. Whether you're moving abroad for Erasmus, travelling between cities on weekends, or waiting for a late check-in, Stasher ensures your luggage is secure so you can enjoy your adventures worry-free.With your ESNcard, you get 10 percent off of luggage storage. Stasher makes it easy to store your bags at trusted locations for a few hours or several days, all through a simple, stress-free online process. Travel light, explore freely, and rest assured your belongings are in safe hands.",
        "the_deal": "ESNcard holders enjoy: 10 percent discount on all luggage storage bookings. Access to a global network of trusted storage locations. Flexible storage times, from a few hours to several days. A fully online booking process, quick and hassle-free.",
        "how_to": [
            "Go to the Stasher website for ESNcard holders: https://stasher.com/?ref=zwriytb.",
            "Choose your storage location and dates.",
            "Proceed to checkout; your code will be applied automatically.",
            "Store your luggage and enjoy your trip!"
        ],
        "valid_from": "",
        "valid_until": "",
        "terms_and_conditions": "Your ESNcard discount is available year-round at locations worldwide.",
        "link_to": "https://esncard.org/discount/stasher"
    },
    {
        "provider": "Spotahome",
        "category": "Accommodation",
        "description": "Spotahome is the ultimate platform for international mid-to-long term accommodation, helping students find Erasmus flats without the stress of multiple property visits. With Spotahome, all properties are checked in person, photographed, and filmed, so you can explore your future home through detailed listings and video tours. As an ESNcard holder, you get 25 percent off the reservation fee on your Spotahome booking. Spotahome saves you time, money, and stress by letting you book your accommodation entirely online, from searching to confirmation, while providing personal guidance from a dedicated booking agent.",
        "the_deal": "ESNcard holders enjoy: 25 percent discount automatically applied to the reservation fee. Fully verified listings with photos, videos, and detailed property info. Personalised property alerts and support from a dedicated booking agent. The ability to search by city, price range, bedroom type, bills included, and more.",
        "how_to": [
            "Go to the Spotahome website for ESNcard holders: https://esn.spotahome.com/",
            "Search for properties on the Spotahome website by city, dates, budget, and preferences.",
            "Make a booking request, and the landlord will respond within 24 hours.",
            "If your first choice isn't available, a dedicated agent will help find alternatives.",
            "Enter promo code 'ESN25' at checkout",
            "Your 25 percent discount is automatically applied to the reservation fee."
        ],
        "valid_from": "",
        "valid_until": "",
        "terms_and_conditions": "",
        "link_to": "https://esncard.org/spotahome"
    },
    {
        "provider": "Ferryhopper International",
        "category": "Travel and Transport",
        "description": "Discover a smarter way to travel by ferry with Ferryhopper, the leading ferry search and booking platform. Compare routes, schedules, and fares from over 160 ferry operators across Europe and beyond, all in one place. Whether you're island hopping in Greece, exploring the Italian coast, discovering Spain, sailing through Croatia, or planning your next adventure in Northern Europe, Ferryhopper makes finding and booking the perfect ferry fast, easy, and hassle-free. Choose your next destination with Ferryhopper and Always Take the Scenic Route!",
        "the_deal": "ESNcard holders enjoy: 10 percent discount on the base fare of all standard international routes available on the Ferryhopper platform. 5 percent discount on Greek domestic routes. A seamless booking experience, including indirect routing and island-hopping options. Easy access to e-tickets directly through the Ferryhopper app or website.",
        "how_to": [
            "Log in with your ESNcard account.",
            "Grab your exclusive promo code clicking the 'Claim voucher button'.",
            "Search for your desired routes on the Ferryhopper app or website.",
            "Apply the promo code at checkout and set sail!"
        ],
        "valid_from": "",
        "valid_until": "",
        "terms_and_conditions": "The promo code is valid for standard ferry ticket bookings made through the Ferryhopper website or app until 01/09/2027 and can be used for trips taking place until 31/12/2027. The discount applies to the total ticket price and can be combined with any promotional offer or other discount.",
        "link_to": "https://esncard.org/discount/ferryhopper-international-0"
    },
    {
        "provider": "Ryanair",
        "category": "Travel and Transport",
        "description": "Ryanair is Europe's number one airline, carrying over 150 million passengers each year on more than 2,400 daily flights, connecting over 200 destinations in 40 countries. As the official carrier of the Erasmus Student Network, Ryanair makes travelling across Europe fast, affordable, and convenient for students.",
        "the_deal": "ESNcard holders enjoy: 15 percent discount on 4 single flights (or 2 return flights). Tailored in-journey offers on the Ryanair mobile app.",
        "how_to": [
            "Register at ESNcard.org. As this data will be used to validate your ESNcard during your flight booking process, please, remember to fill in all the blanks in your user profile - also your ESNcard number.",
            "Go to myRyanair (https://help.ryanair.com/hc/en-gb) and sign-up (or log in if you already have an account).",
            "Add your details in the 'Erasmus' tab of your myRyanair dashboard. Ensure they match your ESNcard user profile data (use the same names, pay attention to typos, etc.).",
            "Wait until your ESNcard and other details are validated. This is not live validation, so that it might take a few days.",
            "Once it is validated, use the booking widget at the bottom of the Erasmus section of your myRyanair dashboard to make your bookings at a discounted rate. Only bookings made using this widget will be considered for the discount, so make sure you do not use the normal booking engine of Ryanair or any other booking systems."
        ],
        "valid_from": "5th October 2026",
        "valid_until": "15th May 2027",
        "terms_and_conditions": "The partnership applies from 5 October 2026 to 12 June 2027. Bookings for the Erasmus discount can be made between 5 October 2026 and 15 May 2027. Travel must take place between 2 November 2026 and 12 June 2027. Tickets must be booked at least 28 days in advance. The ESNcard must be valid at the time of booking and flying; otherwise, you may be asked to pay the difference. Tickets are non-refundable. UPDATE September 2026: The new Ryanair partnership agreement will apply from 5 October 2026. ESNcard holders will receive a 15 percent discount on 4 one-way flights (or 2 return flights), subject to the booking and travel conditions above.",
        "link_to": "https://esncard.org/ryanair"
    },
    {
        "provider": "Zalando",
        "category": "Shopping",
        "description": "Zalando is Europe's leading online fashion and lifestyle platform, offering clothing, shoes, accessories, and beauty products from thousands of brands. With a wide range of styles and collections, Zalando makes it easy for students to express themselves, stay on trend, and enjoy convenient online shopping.",
        "the_deal": "With your ESNcard, you can enjoy a 10 percent discount on gift cards to start shopping. Treat yourself to trendy and timeless styles from Zalando and its partners and find that special item to love.",
        "how_to": [
            "Click the Zalando gift card link operated by our partner Get Gifted: https://www.getgifted.com/esn",
            "Select your country.",
            "Choose whether the gift card is for yourself or someone else.",
            "Enter the gift card amount, you will receive it with 10 percent off.",
            "Select delivery via email or SMS.",
            "Go to the Zalando website and apply the gift card code at checkout."
        ],
        "valid_from": "",
        "valid_until": "",
        "terms_and_conditions": "Available year-round. The 10 percent discount applies each time you purchase a new Zalando gift card. The gift cards may be redeemed on products from Zalando's extensive fashion assortment, including clothing, shoes, kidswear, sportswear, and a wide range of accessories. Please note that they cannot be redeemed on non-fashion items such as beauty and self-care products, sports equipment, jewellery, lifestyle products, electronics, or homeware. Each gift card remains valid for five years after the purchase date.",
        "link_to": "https://esncard.org/discount/q2-zalando-spain"
    },
    {
        "provider": "MEININGER Hotels",
        "category": "Accommodation",
        "description": "MEININGER Hotels is your central, affordable base for exploring Europe's best cities. Stay in the heart of the action, meet other travelers and make the most of your trip. Choose a bed in a shared dorm (including female-only dorms) or book a private room for up to 6 people. Every room comes with its own bathroom.",
        "the_deal": "ESNcard holders enjoy:10 percent discount on bookings at all MEININGER hotels across Europe. Access to shared or private rooms with private bathrooms. Social spaces to meet other travellers, including lounges, bars, and game zones. Guest kitchens for cooking and socialising.",
        "how_to": [
            "Log in with your ESNcard account.",
            "Grab your voucher code.",
            "Make your booking on the MEININGER website using the promo code.",
            "Enjoy your stay!"
        ],
        "valid_from": "1th July 2026",
        "valid_until": "31th October 2027",
        "terms_and_conditions": "The promo code applies to reservations for up to 20 people on our FIX and FLEX rates, is subject to availability and can't be used in combination with another promotion. Valid for bookings made between 2026-07-01 and 2027-10-31 for stay dates from 2026-07-01 until 2027-12-31. The code is valid for all hotels with the exception of the blackout dates", 
        "link_to": "https://esncard.org/discount/meininger-hotels"
    },
    {
        "provider": "Runna by Strava",
        "category": "Sports",
        "description": "Whether you're preparing for your first 5K, aiming for a faster personal best or training for a marathon, Runna provides personalised running plans to help you train with confidence and stay motivated in your mobility experience.",
        "the_deal": "ESN members can enjoy: 1 month free of Runna's personalised running training plans. Tailored running programmes adapted to your goals, experience and schedule. Guided workouts designed to help you improve your pace, endurance and performance. Support for runners of all levels, from beginners to experienced athletes. Strength training, conditioning and mobility support to complement your running.",
        "how_to": [
            "Log in with your ESNcard account.",
            "Access the Runna offer through the personal code provided by ESN under the 'Claim Voucher' button.",
            "Create your Runna account.",
            "Activate your 1-month free trial with the code.",
            "Set your running goals and follow your personalised training plan.",
            "Start training and take your running to the next level!"
        ],
        "valid_from": "",
        "valid_until": "",
        "terms_and_conditions": "The offer is available to ESNcard holders with an active membership who are new to Runna. The 1-month free trial is subject to the applicable offer terms and conditions.", 
        "link_to": "https://esncard.org/discount/runna-strava"
    },
    {
        "provider": "NordVPN",
        "category": "Services",
        "description": "NordVPN is one of the world's leading cybersecurity solutions, developed by Nord Security—the same company behind Saily, NordPass, and NordLocker. By encrypting your internet traffic and hiding your IP address, NordVPN makes your online actions private and your connection secure. It is the perfect tool for browsing, streaming, shopping, or traveling abroad while protecting your personal data from hackers, advertisers, and surveillance. With NordVPN, you route your internet traffic through an encrypted tunnel to one of over 6,000 servers across 110+ countries. Enjoy fast, stable, and private access to global content on up to 10 devices simultaneously, backed by advanced threat protection and a strict no-logs policy.",
        "the_deal": "Users enjoy: NordVPN: 15 percent off 2-year plans for new users (campaign extended until October 21st; excludes Italy and Switzerland local campaigns). NordPass Individual: 2-year plan + 3 months extra at 53 percent off (from €1.39/$1.39/£1.09) or 1-year plan at 33 percent off (from €1.99/$1.99/£1.49). NordPass Family: 2-year plan + 3 months extra at 58 percent off (from €2.49/$2.49/£1.89) or 1-year plan at 38 percent off (from €3.69/$3.69/£2.69). Advanced privacy protection, threat blocking, public Wi-Fi security, and high-speed NordLynx protocol across up to 10 devices.",
        "how_to": [
            "Click to get your discount HERE: https://nordvpn.com/special/?utm_medium=affiliate&utm_term=&utm_content=&utm_source=aff49694&utm_campaign=off15",
            "Choose a plan and download the app.",
            "Connect with one click and let NordVPN run seamlessly in the background.",
            "Enjoy secure and private browsing!"
        ],
        "valid_from": "",
        "valid_until": "",
        "terms_and_conditions": "NordVPN Offer: Extended campaign runs until October 21st (local campaigns apply for Italy and Switzerland). NordPass Special Offer: Valid for purchases made between July 29 and September 9.",
        "link_to": "https://esncard.org/discount/nordvpn"
    },
    {
        "provider": "Flibco INTERNATIONAL",
        "category": "Travel and Transport",
        "description": "Flying home, going on exchange, or planning a weekend trip? Flibco is your go-to travel companion for fast, comfortable and convenient airport transfers across Europe and the UK. Connecting major city centres with airports such as Brussels, Barcelona, Frankfurt, Milan, Pisa, London and more, Flibco gets you from the airport to the city centre and back with direct and convenient connections.",
        "the_deal": "ESNcard holders enjoy: 10 percent discount on Flibco airport shuttle tickets. Direct connections between airports and city centres. Routes connecting major destinations across Europe and the UK. Comfortable travel with free Wi-Fi, power outlets and extra legroom. Easy booking through the Flibco website or app.",
        "how_to": [
            "Log in with your ESNcard account to get your unique Flibco voucher code.",
            "Visit: https://www.flibco.com/en?partnerId=ESN_International&utm_source=qrcode&utm_medium=affiliate&utm_campaign=affiliate_Int__ESN_International",
            "Choose your route and travel date.",
            "Enter your ESNcard discount code at checkout.",
            "Enjoy your journey!"
        ],
        "valid_from": "31 August 2026",
        "valid_until": "31 December 2027",
        "terms_and_conditions": "The voucher provides 10 percent off Flibco airport shuttle tickets on all Flibco-operated routes, booked via the Flibco website or app. The discount is valid for bookings made in EUR or GBP until 31 December 2027, with a maximum of 5 bookings per student.",
        "link_to": "https://esncard.org/discount/flibco-international"
    },
    {
        "provider": "ExpressVPN",
        "category": "Services",
        "description": "ExpressVPN is pleased to support Erasmus students with special discounts on all their best value plans. A VPN, or Virtual Private Network, is an instant upgrade to your time studying abroad, giving you easy, safe, and fast internet wherever you are. Stream your favorite shows from home, browse with real privacy, and get reliable connectivity on all your devices from anywhere. Plus, stay protected against hackers, trackers, and online surveillance. Our suite features ad blocking, anti-malware, private email, and you can even get free eSIM data on selected plans!",
        "the_deal": "Special Offers for ESNcard Holders: 24 Months + 4 Bonus Months: Basic: $2.99/month (80 percent off) / €2.49 (80 percent off) Advanced: $4.49/month (73 percent off) / €3.99 (73 percent off) Pro: $7.49/month (67 percent off) / €6.49 (67 percent off)",
        "how_to": [
            "Go to the ExpressVPN website: https://www.expressvpn.com/top/streaming-sports/fifa-world-cup?xvcid=2Id2WtX8pxyZWov2HUT2BQ%3AJUkrRigwn21vJWk0&shareid=&irclickid=2Id2WtX8pxyZWov2HUT2BQ%3AJUkrRigwn21vJWk0&irgwc=1&afsrc=1",
            "Select your preferred plan",
            "Activate your discount and enjoy a private, secure connection wherever you go"
        ],
        "valid_from": "31 August 2026",
        "valid_until": "9th September 2026",
        "terms_and_conditions": "The Back to campus campaign will run from now till.",
        "link_to": "https://esncard.org/discount/expressvpn"
    },
    {
        "provider": "Fever",
        "category": "Culture and Leisure",
        "description": "Fever is the number one live-entertainment discovery platform, helping students and travelers find the best experiences in +300 of the world’s largest cities. From concerts and exhibitions to nightlife and unique pop-ups, Fever makes it easy to discover activities that turn your Erasmus experience into unforgettable memories.",
        "the_deal": "ESNcard holders enjoy: 10 percent discount on all Fever Originals through the regular ESNcard voucher. Exclusive Eonarium offer: Use promo code ESNEONARIUM10 when booking eligible Eonarium experiences. Access to unique experiences, concerts, exhibitions, food experiences, sports events, and more. A curated selection of events designed to help you explore your city and create unforgettable memories.",
        "how_to": [
            "Visit the Fever platform: https://feverup.com/en",
            "Browse Fever Originals or find an eligible Eonarium experience in your city.",
            "For Fever Originals, claim your ESNcard voucher to activate the 10 percent discount.",
            "For Eonarium, enter the promo code ESNEONARIUM10 during checkout to redeem the offer.",
            "Complete your booking and enjoy your experience!"
        ],
        "valid_from": "31 August 2026",
        "valid_until": "31th December 2026",
        "terms_and_conditions": "The regular ESNcard discount is available year-round for eligible Fever Originals experiences. The Eonarium promo code 'ESNEONARIUM10' is valid until December 31, 2026, subject to the offer terms. Eonarium Promo Code Terms: Valid for one use per user, for up to five tickets. Cannot be combined with other active promotions.",
        "link_to": "https://esncard.org/discount/fever"
    },
    {
        "provider": "FlixTrain",
        "category": "Travel and Transport",
        "description": "FlixTrain offers fast, affordable, and comfortable train travel across Germany and Sweden. With an expanding network connecting major cities like Berlin, Munich, Cologne, Frankfurt, Stuttgart, Stockholm, and Gothenburg, FlixTrain makes it easy for students to explore Europe sustainably.",
        "the_deal": "ESNcard holders enjoy: 15 percent discount on FlixTrain trips within Germany. Guaranteed seating assigned for free. Free Wi-Fi and access to the onboard Entertainment portal. The option to combine FlixTrain and FlixBus for flexible travel.",
        "how_to": [
            "Log in with your ESNcard account to get your unique voucher code (up to 12 vouchers per card).",
            "Visit the FlixBus or FlixTrain website or app.",
            "Select your FlixTrain connection.",
            "Apply your voucher code before payment to receive 15 percent off.",
            "Enjoy your ride!"
        ],
        "valid_from": "7th January 2026",
        "valid_until": "17th December 2026",
        "terms_and_conditions": "The voucher is valid for travel dates between 07.01.2026 and 17.12.2026",
        "link_to": "https://esncard.org/flixtrain"
    },
    {
        "provider": "Revolut",
        "category": "Services",
        "description": "Revolut is your travel companion digital bank built for the Erasmus generation. Stay in total control of your money, spend like a local in foreign currencies without markup, and manage your budget effortlessly with friends. Send cash instantly across borders, split bill tabs in seconds, and get your physical card delivered right to your dorm doorstep.",
        "the_deal": "As an ESNcard holder, you can unlock exclusive Revolut offers: 2 months of Revolut Premium FREE: Enjoy additional travel and everyday benefits. FREE physical card delivery: Get your Revolut physical card delivered without paying a delivery fee. Revolut Student Benefits: Exclusive subscriptions, 2x RevPoints and boosted savings rates.",
        "how_to": [
            "Go to the Revolut website: https://www.revolut.com/nl-NL/esn-nl/?irclickid=RV-3DOX5zxyZU4SS63W5gXOfUkrREVS%3A21vJWk0&irgwc=1&afsrc=1&p=i0&ext=1439729&RA=&c=9626&af_c_id=1439729&af_sub_siteid=Erasmus+Student+Network+AISBL&gwlurl=https%3A%2F%2Fwww.revolut.com%2Fnl-NL%2Fesn-nl%2F%3Firclickid%3DRV-3DOX5zxyZU4SS63W5gXOfUkrREVS%3A21vJWk0&irgwc=1&afsrc=1&p=i0&ext=1439729&RA=&af_click_lookback=30d&af_media_type=%7Bif%28propertytype&idfa=%7Bappleifa%7D&advertising_id=%7Bgoogleaid%7D&af_siteid=1439729&secondary_publisher=1439729&pid=impactradius_int&click_id=RV-3DOX5zxyZU4SS63W5gXOfUkrREVS%3A21vJWk0&clickid=RV-3DOX5zxyZU4SS63W5gXOfUkrREVS%3A21vJWk0&clickid=RV-3DOX5zxyZU4SS63W5gXOfUkrREVS%3A21vJWk0&clickid=RV-3DOX5zxyZU4SS63W5gXOfUkrREVS%3A21vJWk0",
        ],
        "valid_from": "31th October 2026",
        "valid_until": "31th December 2027",
        "terms_and_conditions": "Benefits available until 31 December 2027. Available for university students aged 18 to 24 in Spain, Portugal, Romania and the Netherlands. In Italy, available for students aged 18 to 25 who enrol until 1 September 2027. RevPoints T&Cs apply.",
        "link_to": "https://esncard.org/discount/revolut-0"
    },
    {
        "provider": "Airalo e-SIM",
        "category": "Services",
        "description": "Airalo is excited to support Erasmus students with exclusive discounts on global connectivity. An eSIM, or digital SIM card, is an essential upgrade for your time studying abroad, providing instant, affordable, and reliable mobile data without the need for physical SIM cards. Stay connected with local data plans in over 200 countries and regions, allowing you to navigate new cities, share your journey, and stay in touch with home the moment you land. Plus, avoid expensive roaming charges and keep your original number active for calls and messages while you explore the world.",
        "the_deal": "Special Offers for ESNcard Holders Using the discount code at checkout: ESN26 for 15% Autumn Campaign: Using the discount code at checkout: ESN20 for 20% (first sale use only)",
        "how_to": [
            "Go to the Airalo website: https://www.airalo.com/?adj_adgroup=ErasmusStudentNetwork(ESN)AFF&adj_t=1q5tsa0i&code=ESN26",
            "Select your preferred plan",
            "Activate your discount using the code and enjoy staying connected wherever you go!"
        ],
        "valid_from": "31th October 2026",
        "valid_until": "1th January 2027",
        "terms_and_conditions": "This offer ends on 1st January 2026.",
        "link_to": "https://esncard.org/discount/airalo-e-sim"
    },
    {
        "provider": "FlixBus",
        "category": "Travel and Transport",
        "description": "FlixBus is Europe's leading intercity bus operator, connecting over 2,500 destinations in 39 countries. By combining innovative digital tools with traditional road transport, FlixBus offers a sustainable, safe, and affordable travel option for students exploring Europe.",
        "the_deal": "ESNcard holders enjoy: 10 percent discount on FlixBus trips across the entire network. A simple and convenient booking process via the app.",
        "how_to": [
            "Log in with your ESNcard account to get your unique voucher code (up to 12 vouchers per card).",
            "Search for your destination on the FlixBus app.",
            "Select your travel date and time.",
            "Enter your ESNcard discount code before payment.",
            "Get on board, relax, and enjoy your ride!"
        ],
        "valid_from": "15th September 2026",
        "valid_until": "15th December 2026",
        "terms_and_conditions": "The voucher is valid for travel dates between 15.09.2026 and 15.12.2026.",
        "link_to": "https://esncard.org/discount/flixbus-1"
    },
    {
        "provider": "Worldpackers",
        "category": "Accommodation",
        "description": "Travel the world, discover new cultures and make meaningful connections! Worldpackers connects travellers with hosts around the world through volunteering and work-exchange opportunities, allowing you to explore new destinations, develop new skills and experience local cultures in a unique way. Whether you're travelling solo or with friends, find opportunities that match your interests and make your next adventure more meaningful.",
        "the_deal": "ESNcard holders enjoy exclusive benefits on Worldpackers memberships: 3 months free on the Solo Trips membership plan. 10 percent discount on all other Worldpackers membership plans: Solo Pack. Solo Pack Plus. Couples/Friends Trips. Couples/Friends Pack. Couples/Friends Pack Plus. Access to volunteering and work-exchange opportunities with hosts worldwide. Discover new destinations, gain experience, develop skills and connect with local communities.",
        "how_to": [
            "Log in with your ESNcard account on ESNcard.org.",
            "Access the Worldpackers benefit and retrieve your exclusive voucher code under the 'Claim Voucher Button'.",
            "Choose your preferred Worldpackers membership plan.",
            "Apply the corresponding voucher code during the membership registration or checkout process.",
            "Enjoy your Worldpackers membership and start planning your next adventure!"
        ],
        "valid_from": "1th January 2027",
        "valid_until": "31th January 2028",
        "terms_and_conditions": "This offer is exclusively available to valid ESNcard holders and applies to Worldpackers membership plans as specified above. The three-month free membership benefit applies to the Solo Trips plan, while the 10 percent discount applies to the other five membership plans.",
        "link_to": "https://esncard.org/discount/worldpackers"
    },
    {
        "provider": "Bounce",
        "category": "Services",
        "description": "Exploring a new city? Don't let your luggage slow you down! Whether you're travelling between destinations, arriving before check-in or making the most of your last day abroad, Bounce makes it easy to store your luggage safely and explore hands-free. With thousands of luggage storage locations worldwide, you can drop off your bags and enjoy your trip without carrying them around.",
        "the_deal": "ESNcard holders enjoy: 10 percent discount on luggage storage bookings with Bounce. Convenient luggage storage locations in cities around the world. More freedom to explore cities without carrying your bags. A simple and convenient way to store your luggage while travelling.",
        "how_to": [
            "Log in with your ESNcard account.",
            "Access your exclusive Bounce discount through the ESNcard offer page.",
            "Follow the promotional link or use the provided discount code when booking with Bounce.",
            "Drop off your luggage and enjoy exploring hands-free!"
        ],
        "valid_from": "",
        "valid_until": "",
        "terms_and_conditions": "The 10 percent discount applies to eligible luggage storage bookings made through Bounce using the designated ESNcard promotional link or discount code. Please check the booking conditions and availability on the Bounce platform.",
        "link_to": "https://esncard.org/discount/bounce"
    }
]


DB_DIR = str("chroma_multimodal")

# ==========================================================================================================
# Embedding Models
# ==========================================================================================================

_text_model = None

def _get_text_model():
    global _text_model
    if _text_model is None:
        _text_model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    return _text_model

def embed_texts(texts, batch_size=64):
    return _get_text_model().encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,  # cosine-ready
    ).astype(np.float32)



# ==========================================================================================================
# Beginning of execution
# ==========================================================================================================

def index_partners_by_content():

    # --------------------------------------- Loader ---------------------------------------

    with open("./Data/esn_partners.json", "r") as f:
        files = json.load(f)

    print(f"✅ Loaded files: {len(files)}")

    # --------------------------------------- Docs ---------------------------------------

    docs = []

    for i, r in enumerate(files):
        content = (
            f"provider: {r.get('provider', "")}\n"
            f"discount category: {r.get('category', "")}\n"
            f"description: {r.get('description', "")}\n"
        )

        docs.append(
            Document(
                page_content=content.strip(),
                metadata={
                    "doc_id": f"partner_{i}",
                    "the_deal": r.get("the_deal", ""),
                    "how_to": r.get("how_to") or ["none"],
                    "valid_from": r.get("valid_from", ""),
                    "valid_until": r.get("valid_until", ""),
                    "terms_and_conditions": r.get("terms_and_conditions", ""),
                    "link_to": r.get('link_to', "")
                },
            )
        )

    # --------------------------------------- Embeddings ---------------------------------------

    embeddings = embed_texts([d.page_content for d in docs]).tolist()

    # --------------------------------------- Vector Store ---------------------------------------

    partners_db = Chroma(collection_name="partners", persist_directory=DB_DIR)

    partners_db._collection.upsert(
        ids=[d.metadata["doc_id"] for d in docs],
        embeddings=embeddings,
        documents=[d.page_content for d in docs],
        metadatas=[d.metadata for d in docs],
    )

    print("✅ DB ready")



def main():

    with open("./Data/esn_partners.json", "w", encoding="utf-8") as f:
        json.dump(ESN_PARTNERSHIPS, f, indent=2)

    index_partners_by_content()

    chromadb = Chroma(collection_name="partners", persist_directory=f"./{DB_DIR}")

    q_vec = embed_texts(["Cheap Flights to Spain"])[0]  # 512-d, cosine-ready

    res = chromadb._collection.query(
        query_embeddings=[q_vec.tolist()],
        n_results=1,
        where=None,
        include=["documents", "metadatas", "distances"],
    )

    print("[Retrieval Result]:", res["metadatas"][0])
    print("[Retrieval Result ('the_deal')]:", res["metadatas"][0][0]["the_deal"])
    print("[Retrieval Result ('how_to')]:", res["metadatas"][0][0]["how_to"])



if __name__ == "__main__":
    main()