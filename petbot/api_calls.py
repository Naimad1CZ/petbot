import requests
import datetime
from petbot.city_name_correction import cities_dictionary, cities_and_villages_list
import difflib
from ddgs import DDGS
from ddgs.exceptions import DDGSException

def call_general_current_information(query):
    with DDGS() as ddgs:
        try:
            res = ddgs.text(query, region="cz-cs", backend="wikipedia,brave,duckduckgo", safesearch="on", max_results=15)
        except DDGSException as e:
            return f'Výsledky internetového vyhledávání na dotaz "{query}":\n' + '{"čas právě teď": "' + call_current_datetime() + '", "výsledky hledání": ' + str(e) + '}'

        search_results = []
        for item in res:
            search_results.append({
                'title': item.get('title', '').strip(),
                'snippet': item.get('body', '').strip()
            })
        return f'Výsledky internetového vyhledávání na dotaz "{query}":\n' + '{"čas právě teď": "' + call_current_datetime() + '", "výsledky hledání": ' + str(search_results) + '}'

days_cz = {
    0: "pondělí",
    1: "úterý",
    2: "středa",
    3: "čtvrtek",
    4: "pátek",
    5: "sobota",
    6: "neděle"
}

def call_current_time():
    # returns string with current time (hours in minutes), in current timezone
    res = datetime.datetime.now().strftime('%H:%M')
    return res

def call_current_datetime():
    # returns string with current day of the week and date and time (hours and minutes), in current timezone
    now = datetime.datetime.now()
    day_cz = days_cz[now.weekday()]
    res = day_cz + now.strftime(' %Y-%m-%d %H:%M')
    return res

def call_sensors():
    # return string with data from sensors
    return '[čas právě teď: ' + call_current_datetime() + ']\nInformace ze senzorů: senzory nejsou dostupné.'
    # old dummy data
    # there is a sensor for temperature inside, whether the windows is open or closed, lightbulb state (on/off) for bedroom and kitchen, and whether the door is locked or not
    # make it look like JSON
    #return 'Informace ze senzorů: {"čas právě teď": "' + call_current_datetime() + '", "teplota": "20 °C", "okno": "otevřené", "žárovky": {"ložnice": "zapnuto", "kuchyně": "vypnuto"}}'


def call_knowledge_base(client_id, knowledge_base_content):
    # return string with data with knowledge base with practical information about the pacient, his family, his daily schedule and the facility he lives in
    # for now, return data from dummy file.
    # later, files (with pacient's data) and potential data security will be handled differently
    if knowledge_base_content:
        res = '[čas právě teď: ' + call_current_datetime() + ']\nZnalostní báze o pacientovi:\n' + knowledge_base_content
        return res

    # Fallback to loading from file
    filename = 'petbot/' + 'pacient' + '.txt'
    try:
        with open(filename, 'r', encoding='utf-8') as file:
            x = file.read()
            res = '[čas právě teď: ' + call_current_datetime() + ']\nZnalostní báze o pacientovi:\n' + x
            return res
    except FileNotFoundError:
        return "Error: Knowledge base file not found."

weather_codes = {
        0: "jasno",
        1: "skoro jasno",
        2: "oblačno",
        3: "zataženo",
        45: "mlha",
        48: "mrznoucí mlha",
        51: "mrholení slabé",
        53: "mrholení mírné",
        55: "mrholení silné",
        56: "mrznoucí mrholení slabé",
        57: "mrznoucí mrholení silné",
        61: "déšť slabý",
        63: "déšť mírný",
        65: "déšť silný",
        66: "mrznoucí déšť slabý",
        67: "mrznoucí déšť silný",
        71: "sněžení slabé",
        73: "sněžení mírné",
        75: "sněžení silné",
        77: "sněhové krupky",
        80: "dešťové přeháňky slabé",
        81: "dešťové přeháňky mírné",
        82: "dešťové přeháňky silné",
        85: "sněhové přeháňky slabé",
        86: "sněhové přeháňky silné",
        95: "bouřka",
        96: "bouřka s krupobitím",
        99: "bouřka s velkými kroupami"
    }

def get_first_czech_location_or_first_location(results):
    # In a list of results, and they all have item 'country'. Return 'latitude' and 'longitude' of the first item with
    # 'country' == 'Czechia'. If there is no such item, return 'latitude' and 'longitude' of the first item.
    for result in results:
        if result['country'] == 'Czechia':
            return (result['latitude'], result['longitude']), result['name']
    return (results[0]['latitude'], results[0]['longitude']), results[0]['name']

def call_weather_api(city, lat_long):
    # city should be string with the name of the city, or None
    # lat_long should be tuple (latitude, longitude), or None

    if city is None:
        return "Error: Cannot determine weather - location information unavailable"

    if lat_long is None:
        city = city.strip()
        # cities_dictionary is a dictionary of Czech cities in 6th case (lokál) as keys and their names in nominative case as values
        # we could sometimes get the city in 6th case, in this case this will convert it to correct nominative case
        # if the city is not in the dictionary, it will return the city unchanged
        city = cities_dictionary.get(city, city)

        geocoding_api_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=10&language=en&format=json"
        response = requests.get(geocoding_api_url)
        if response.status_code == 200:
            data = response.json()
            if 'results' in data:
                lat_long, city = get_first_czech_location_or_first_location(data['results'])
            else:
                # Sometimes LLM tries to create nominative case but makes mistake in it.
                # If the location is not found by geocoding API, try tu use closest match from the list of all Czech cities and villages
                close_matches = difflib.get_close_matches(city, cities_and_villages_list, n=1, cutoff=0.8)
                # If there is a close match, call this function again with corrected city name
                if len(close_matches) > 0:
                    city = close_matches[0]
                    return call_weather_api(city, None)
                else:
                    return "Error: Cannot determine weather - location not found"
        else:
            return "Error: Cannot determine weather - unable to retrieve location data"

    weather_forecast_api_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat_long[0]}&longitude={lat_long[1]}&current=temperature_2m,is_day,weather_code&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,sunrise,sunset&timezone=Europe%2FBerlin&forecast_days=3"
    response = requests.get(weather_forecast_api_url)
    if response.status_code == 200:
        data = response.json()

        curr_weather_code = weather_codes[data['current']['weather_code']]
        curr = ('{"čas_právě_teď": "' + call_current_datetime() + '"' +
                ', "město": "' + city + '"' +
                ', "teplota_c": ' + str(round(data['current']['temperature_2m'])) +
                ', "stav": "' + curr_weather_code + '"'
                ', "je_den": ' + str(bool(data['current']['is_day'])) + '}')

        today_weather_code = weather_codes[data['daily']['weather_code'][0]]
        today = ('{"stav": "' + today_weather_code + '"' +
                 ', "max_teplota_c": ' + str(round(data['daily']['temperature_2m_max'][0])) +
                 ', "min_teplota_c": ' + str(round(data['daily']['temperature_2m_min'][0])) +
                 ', "úhrn_srážek_mm": ' + str(round(data['daily']['precipitation_sum'][0])) +
                 ', "východ_slunce": "' + data['daily']['sunrise'][0][-5:] + '"' +
                 ', "západ_slunce": "' + data['daily']['sunset'][0][-5:] + '"' + '}')

        tomorrow_weather_code = weather_codes[data['daily']['weather_code'][1]]
        tomorrow = ('{"stav": "' + tomorrow_weather_code + '"' +
                    ', "max_teplota_c": ' + str(round(data['daily']['temperature_2m_max'][1])) +
                    ', "min_teplota_c": ' + str(round(data['daily']['temperature_2m_min'][1])) +
                    ', "úhrn_srážek_mm": ' + str(round(data['daily']['precipitation_sum'][1])) +
                    ', "východ_slunce": "' + data['daily']['sunrise'][1][-5:] + '"' +
                    ', "západ_slunce": "' + data['daily']['sunset'][1][-5:] + '"' + '}')

        day_after_tomorrow_weather_code = weather_codes[data['daily']['weather_code'][2]]
        day_after_tomorrow = ('{"stav": "' + day_after_tomorrow_weather_code + '"' +
                    ', "max_teplota_c": ' + str(round(data['daily']['temperature_2m_max'][2])) +
                    ', "min_teplota_c": ' + str(round(data['daily']['temperature_2m_min'][2])) +
                    ', "úhrn_srážek_mm": ' + str(round(data['daily']['precipitation_sum'][2])) +
                    ', "východ_slunce": "' + data['daily']['sunrise'][2][-5:] + '"' +
                    ', "západ_slunce": "' + data['daily']['sunset'][2][-5:] + '"' + '}')

        return f'Výsledek dotazu na počasí v místě {city}:\n' + '{"počasí_právě_teď": ' + curr + ', "předpověď_počasí_dnes": ' + today + ', "předpověď_počasí_zítra": ' + tomorrow + ', "předpověď_počasí_pozítří": ' + day_after_tomorrow  +'}' + '\n Pozdější předpověď počasí (za 3 dny, 4 dny, za týden apod.) není dostupná.'
    else:
        return "Error: Unable to retrieve current weather data"


