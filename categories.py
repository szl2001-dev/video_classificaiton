CATEGORY_TAXONOMY = {
    "Entertainment": [
        "Street shoot & Interviews", "Variety Shows", "Comedy Videos", "Skits & Short Plays", "Reaction Videos", "Movie Trailers", "Film & TV Commentary", "Film & TV Clips",
        "Podcasts & Talk Shows", "Toys & Kids Play", "Animal & Pet Videos", "Casual On-Camera Chat",
        "Festivals & Events", "Performing Arts", "Collectibles", "Education & Tutorials",
        "Short Film & Animation", "Video Chat & Calls", "Other"
    ],
    "Gaming": [
        "Game Livestreams", "Game Walkthroughs", "Game Reviews", "Esports Events", "Game Tutorials",
        "Board & Card Games", "Game Highlights & Montages",
        "RPG", "Action & Adventure", "Strategy Games", "Fighting Games", "Shooters",
        "Casual & Puzzle Games", "MOBA", "Rhythm Games", "Game commentary", "Other",
    ],
    "Food": [
        "Cooking Tutorials", "Food Reviews", "Everyday Food & Drinks",
        "Farming & Produce", "Other",
    ],
    "Lifestyle": [
        "Home Renovation & Cleaning", "Fashion & Unboxing", "Life Hacks",
        "Travel Guides", "Travel Scenery", "Daily Vlogs", "Transportation & Railfan", 
        "Pets & Animals", "Rural & Farm Life", "Gardening & Plants", "Fishing", "Other",
    ],
    "Beauty": [
        "Makeup & Skincare", "Hair & Nail Styling",
        "Cosmetic Procedures", "Body Care", "Other",
    ],
    "Culture & Arts": [
        "Drawing Tutorials", "Photography Tips", "Writing Tips", "Book Reviews",
        "Dance Tutorials", "Music",
        "Handicrafts & DIY", "History & Heritage", "Cultural Festivals & Rituals", "Other",
    ],
    "Education": [
        "Programming & Software Tutorials", "Language Courses", "History Explainers",
        "Career & Study Planning", "Business & Communication Skills",
        "Music & Art Tutorials", "Photography & Video Editing", "Academic Courses",
        "Homework Help", "Lectures & Talks", "Medical & Health Education",  
        "Science Experiments", "Professional & Trade Skills", "Device & Software How-To", 
        "Finance & Legal Education", "Device Usage Tutorials",
        "Product Tutorials & Technical Reviews", "Repair & Maintenance Tutorials","Other",
    ],
    "Sports": [
        "Fitness & Training", "Ball Sports", "Sports Tutorials", "Sports Analysis",
        "Motorsports", "Extreme Sports", "Winter Sports", "Swimming & Water Sports", "Combat Sports",
        "Equestrian & Rodeo", "Shooting Sports",
        "Track & Field", "Cycling", "Gymnastics", "Hiking & Mountaineering", "Skateboarding", "Other",
    ],
    "Automotive": [
        "Car Reviews", "Car Ownership Tips", "Driving Tutorials", "Car Modifications",
        "Car Maintenance & Repair", "Motorcycles", "POV Driving & Dashcam", "Car Showcases & Walkarounds", "Vehicle Technology & Features", "Other",
    ],
    "News": [
        "Political & Government Events", "Accident & Disaster Reports", "Crime & Legal Reports",
        "Financial News", "Technology & Science News", "Cultural & Arts News", "Community & Social Events",           
        "Health & Safety Reports", "Weather Forecast", "Expert Interviews", "Human Interest Stories",              
        "Sports", "Other"                                
    ],
    "Knowledge & Science": [
        "Information Technology", "Ecology & Conservation", "Engineering Guides", "Tech Reviews",
        "Math, Physics & Chemistry", "Social Sciences & Humanities", "Construction & Civil Engineering",
        "Medical & Life Sciences", "Nature & Wildlife", "Aviation & Aerospace", "Military Technology & History", 
        "Earth & Ocean Science", "Infrastructure & Industrial Systems", "Industrial Machinery & Processes", "Other",
    ],
    "Anime": [
        "Animated Shorts", "Anime Series", "Anime Clips & Scenes", "Anime Commentary & Analysis", "Anime Reactions", "Anime Compilations & Lists", "Anime Fan Edits & AMVs", "Anime Merchandise & Unboxing", "Other",
    ],
    "Other": [
        "Unavailable / Removed Content", "Other"
    ],
}

# 自动生成一级类别列表
PRIMARY_CATEGORIES = list(CATEGORY_TAXONOMY.keys())

# 自动生成二级类别列表（"Primary-Secondary" 格式）
SECONDARY_CATEGORIES = []
for primary, secondaries in CATEGORY_TAXONOMY.items():
    for secondary in secondaries:
        SECONDARY_CATEGORIES.append(f"{primary}-{secondary}")


def get_category_list_text() -> str:
    lines = []
    for primary, secondaries in CATEGORY_TAXONOMY.items():
        subs = ", ".join(secondaries)
        lines.append(f"- {primary}: {subs}")
    return "\n".join(lines)


def get_secondary_list_text() -> str:
    return ", ".join(SECONDARY_CATEGORIES)


def get_primary_enum_text() -> str:
    """生成带编号的一级类别列表，让模型更明确知道完整集合"""
    return "\n".join(f"{i+1}. {c}" for i, c in enumerate(PRIMARY_CATEGORIES))


def get_secondary_enum_text() -> str:
    """生成带编号的二级类别列表，让模型更明确知道完整集合"""
    return "\n".join(f"{i+1}. {c}" for i, c in enumerate(SECONDARY_CATEGORIES))
