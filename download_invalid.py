from icrawler.builtin import BingImageCrawler

keywords = [
    'people photos',
    'animals photos',
    'nature images',
    'cars',
    'buildings',
    'random objects',
    'mobile screenshots',
    'food images'
]

for keyword in keywords:
   crawler.crawl(keyword='street photography', max_num=50)
crawler.crawl(keyword='wild animals', max_num=50)
crawler.crawl(keyword='food dishes', max_num=50)