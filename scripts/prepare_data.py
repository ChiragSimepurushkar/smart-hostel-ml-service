# ml-service/scripts/prepare_data.py

import pandas as pd
import numpy as np
from pathlib import Path


def generate_training_data():
    """
    Generate high-quality synthetic training data for hostel issues
    with balanced categories and priorities
    """

    # Base training samples
    # Base training samples (Expanded and Corrected)
    training_samples = {
        'PLUMBING': [
            'water leaking from tap in bathroom',
            'toilet flush not working properly',
            'bathroom sink drain blocked',
            'shower head broken need replacement',
            'water pressure very low in room',
            'tap dripping continuously wasting water',
            'bathroom flooding due to pipe leak',
            'hot water not available in morning',
            'water heater making strange noise',
            'bathroom floor always wet leakage problem',
            'geyser not heating water',
            'basin tap stuck cannot turn',
            'drain pipe making gurgling sound',
            'water overflowing from tank',
            'shower water coming out dirty',
            'water flooding whole floor emergency help',
            'sewage backup in bathroom drain',
            'main water line burst flooding corridor',
            'no water supply in the entire wing',
            'flush tank leaking water onto floor'
        ],

        'ELECTRICAL': [
            'power socket not working in room',
            'lights flickering frequently',
            'fan speed regulator broken',
            'electrical short circuit smell burning',
            'ac remote not responding',
            'room lights completely dead',
            'charging point sparking dangerous',
            'inverter beeping continuously',
            'tube light needs replacement',
            'electrical board making buzzing sound',
            'switchboard loose falling off',
            'circuit breaker keeps tripping',
            'extension cord burnt smell',
            'voltage fluctuation damaging devices',
            'power cut affecting single room only',
            'short circuit causing fire sparks emergency',
            'exposed electrical wires in corridor',
            'electric shock from wet wall switch',
            'fan making loud grinding noise',
            'main power board on fire'
        ],

        'CLEANLINESS': [
            'garbage not collected for days',
            'bathroom extremely dirty needs cleaning',
            'cockroaches in room need pest control',
            'corridor not swept daily',
            'washroom very smelly unbearable',
            'dustbin overflowing for week',
            'floor sticky needs mopping',
            'spider webs everywhere ceiling',
            'rats seen in common area',
            'toilet seat broken unhygienic',
            'mold growing on walls bathroom',
            'drain clogged with hair dirt',
            'bed sheets not changed long time',
            'window glass covered thick dust',
            'ants infestation in cupboard',
            'stagnant water in cooler breeding mosquitoes',
            'litter scattered near hostel entrance',
            'unpleasant odor coming from drain',
            'walls stained with spit or dirt',
            'pest control needed for bed bugs'
        ],

        'INTERNET': [
            'wifi not working in room',
            'internet speed very slow',
            'wifi keeps disconnecting repeatedly',
            'cannot connect to hostel wifi',
            'router not responding need restart',
            'lan cable port damaged',
            'wifi password not working',
            'internet down since morning',
            'network signal very weak',
            'ethernet connection not detecting',
            'unable to browse websites',
            'video calls lagging buffering',
            'wifi range not reaching room',
            'router lights blinking red',
            'dns error cannot access sites',
            'total internet blackout in block',
            'wifi signal dropping every 5 minutes',
            'proxy server not responding',
            'high ping making study impossible',
            'network cable cut or broken'
        ],

        'FURNITURE': [
            'bed frame broken dangerous',
            'chair leg loose unstable',
            'cupboard door hinge broken',
            'table wobbling need repair',
            'mattress spring poking uncomfortable',
            'window pane cracked need replacement',
            'door lock jammed cannot open',
            'drawer handle broken missing',
            'study table lamp not working',
            'almirah shelves collapsed',
            'mirror hanging loose may fall',
            'bed making creaking noise',
            'chair armrest broken sharp edge',
            'wardrobe door fell off hinges',
            'desk drawer stuck cannot open',
            'cupboard lock replaced as key lost',
            'book shelf pulling away from wall',
            'curtain rod bracket loose',
            'door handle came off in hand',
            'window grill rusted and loose'
        ],

        'MESS_FOOD': [
            'food quality very poor inedible',
            'food served cold not hot',
            'mess utensils dirty unhygienic',
            'rice undercooked hard',
            'vegetables rotten smell bad',
            'food quantity insufficient',
            'found insect in food emergency',
            'water cooler not working',
            'food poisoning after dinner emergency',
            'breakfast timing too early',
            'stale food served yesterday leftover',
            'milk expired sour taste',
            'plates not washed properly greasy',
            'food lacking salt taste bland',
            'menu repetitive boring everyday same',
            'drinking water tastes like chlorine',
            'flies swarming over food area',
            'undercooked chicken served',
            'caterer staff not wearing gloves',
            'rotten fruit served in breakfast'
        ],

        'SECURITY': [
            'main gate lock broken',
            'cctv camera not working',
            'unauthorized person entering hostel',
            'room door lock not secure',
            'security guard absent at night',
            'hostel gate left open',
            'fire extinguisher expired',
            'emergency exit blocked',
            'lighting poor in corridor unsafe',
            'boundary wall broken gap',
            'strangers roaming corridor suspicious',
            'room key lost need replacement',
            'window grill bars loose',
            'fire alarm not functioning',
            'guard sleeping during duty hours',
            'lost my wallet in common area',
            'suspicious package found near stairs',
            'harassment incident near entrance',
            'fire alarm ringing smoke detected',
            'theft reported in wing b'
        ],

        'MEDICAL': [
            'first aid box empty no supplies',
            'medical room locked unavailable',
            'need doctor urgent health issue',
            'medicine not available pharmacy',
            'fever thermometer broken',
            'ambulance contact number missing',
            'health checkup pending long time',
            'injury need immediate attention help',
            'feeling sick need medical help',
            'allergic reaction need treatment',
            'student fainted in the corridor emergency',
            'severe stomach ache needs doctor',
            'asthma attack urgent medical help',
            'bleeding heavily from deep cut',
            'high fever and shivering'
        ],

        'OTHER': [
            'laundry machine not working',
            'iron press not heating',
            'notice board information outdated',
            'common room tv remote missing',
            'gym equipment broken',
            'library books not returned',
            'complaint box full not emptied',
            'suggestion feedback not addressed',
            'hostel timing rules unclear',
            'parking space insufficient',
            'lift not working stuck on floor',
            'vending machine ate my money',
            'gym fan not working',
            'common room ac leaking',
            'drinking water cooler filter dirty'
        ]
    }

    data = []

    # Generate main dataset
    for category, descriptions in training_samples.items():

        for desc in descriptions:

            text = desc.lower()

            # Priority hierarchy
            if any(word in text for word in [
                'emergency', 'immediate', 'fire', 'injury',
                'gas leak', 'help', 'accident', 'collapse'
            ]):
                priority = 'EMERGENCY'

            elif any(word in text for word in [
                'dangerous', 'short circuit', 'flooding',
                'poisoning', 'burnt', 'sparking', 'shock'
            ]):
                priority = 'HIGH'

            elif any(word in text for word in [
                'broken', 'not working', 'need',
                'problem', 'issue', 'repair', 'replace'
            ]):
                priority = 'MEDIUM'

            else:
                priority = 'LOW'

            category_label = category

            data.append({
                'description': desc,
                'category': category_label,
                'priority': priority
            })

    df = pd.DataFrame(data)

    # Create variations
    variations = []

    for _, row in df.iterrows():

        desc = row['description']

        # Variation 1: synonym replacement
        var1 = (
            desc.replace('not working', 'broken')
                .replace('need', 'require')
                .replace('very', 'extremely')
        )

        if var1 != desc:
            variations.append({
                'description': var1,
                'category': row['category'],
                'priority': row['priority']
            })

        # Variation 2: urgency
        var2 = f"urgent {desc} please fix immediately"

        variations.append({
            'description': var2,
            'category': row['category'],
            'priority': row['priority']
        })

        # Variation 3: location
        var3 = f"{desc} in my hostel room"

        variations.append({
            'description': var3,
            'category': row['category'],
            'priority': row['priority']
        })

    df_var = pd.DataFrame(variations)

    # Merge
    df_final = pd.concat([df, df_var], ignore_index=True)

    # Remove duplicates
    df_final = df_final.drop_duplicates(subset=['description'])

    # Shuffle
    df_final = df_final.sample(frac=1, random_state=42).reset_index(drop=True)

    return df_final


def main():

    base_dir = Path(__file__).parent.parent

    data_dir = base_dir / 'data'
    data_dir.mkdir(exist_ok=True)

    print(f"📂 Data directory: {data_dir}")

    print("🔄 Generating training data...")

    df = generate_training_data()

    output_file = data_dir / 'training_data.csv'

    df.to_csv(output_file, index=False)

    print(f"\n✅ Generated {len(df)} samples")
    print(f"💾 Saved to: {output_file}")

    print("\n📊 Category Distribution:")
    print(df['category'].value_counts().to_string())

    print("\n📊 Priority Distribution:")
    print(df['priority'].value_counts().to_string())

    print("\n📝 Sample Records:")
    print(df.head(5).to_string())

    return df


if __name__ == "__main__":
    main()
