"""
Tunisian Revolution Data Scraper - Extended Version
Downloads articles, PDFs, and diverse sources for RAG system
"""

import requests
from bs4 import BeautifulSoup
import time
import os
from urllib.parse import urlparse
import PyPDF2
from io import BytesIO

# Create data directory
os.makedirs('revolution_data', exist_ok=True)

def clean_filename(url):
    """Create a clean filename from URL"""
    parsed = urlparse(url)
    filename = parsed.path.replace('/', '_').strip('_')
    if not filename:
        filename = parsed.netloc.replace('.', '_')
    return filename[:100]

def download_pdf(url, filename):
    """Download PDF and extract text"""
    try:
        print(f"Downloading PDF: {url}")
        
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        
        # Save original PDF
        pdf_path = os.path.join('revolution_data', filename + '.pdf')
        with open(pdf_path, 'wb') as f:
            f.write(response.content)
        print(f"✓ Saved PDF: {filename}.pdf")
        
        # Try to extract text
        try:
            pdf_reader = PyPDF2.PdfReader(BytesIO(response.content))
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            
            # Save extracted text
            txt_path = os.path.join('revolution_data', filename + '.txt')
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write(f"Source: {url}\n\n")
                f.write(text)
            print(f"✓ Extracted text: {filename}.txt")
        except Exception as e:
            print(f"⚠ Could not extract text from PDF: {str(e)}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error downloading PDF {url}: {str(e)}")
        return False

def scrape_article(url, filename):
    """Scrape article content and save to file"""
    try:
        print(f"Downloading: {url}")
        
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style", "nav", "footer", "header"]):
            script.decompose()
        
        # Get text
        text = soup.get_text()
        
        # Clean up whitespace
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = '\n'.join(chunk for chunk in chunks if chunk)
        
        # Save to file
        filepath = os.path.join('revolution_data', filename + '.txt')
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(f"Source: {url}\n\n")
            f.write(text)
        
        print(f"✓ Saved: {filename}.txt")
        return True
        
    except Exception as e:
        print(f"✗ Error with {url}: {str(e)}")
        return False

# Extended list of sources with diversity
sources = {
    # Wikipedia (Encyclopedic - Multi-language)
    "wikipedia": [
        ("https://en.wikipedia.org/wiki/Tunisian_Revolution", "wiki_revolution_en"),
        ("https://fr.wikipedia.org/wiki/R%C3%A9volution_tunisienne", "wiki_revolution_fr"),
        ("https://ar.wikipedia.org/wiki/الثورة_التونسية", "wiki_revolution_ar"),
        ("https://en.wikipedia.org/wiki/Mohamed_Bouazizi", "wiki_bouazizi_en"),
        ("https://ar.wikipedia.org/wiki/محمد_البوعزيزي", "wiki_bouazizi_ar"),
        ("https://en.wikipedia.org/wiki/Sidi_Bouzid", "wiki_sidibouzid"),
        ("https://en.wikipedia.org/wiki/2010%E2%80%932011_Tunisian_protests", "wiki_protests"),
    ],
    
    # News Articles (Journalistic)
    "news": [
        ("https://www.aljazeera.com/news/2011/1/14/tunisias-ben-ali-flees-amid-unrest", "aljazeera_benali_flees"),
        ("https://www.aljazeera.com/news/2011/1/17/timeline-tunisias-uprising", "aljazeera_timeline"),
        ("https://www.bbc.com/news/world-africa-12157599", "bbc_revolution"),
        ("https://www.bbc.com/news/world-middle-east-12196982", "bbc_protests"),
        ("https://www.theguardian.com/world/2011/jan/14/tunisian-president-flees-country-protests", "guardian_tunisia"),
        ("https://www.nytimes.com/2011/01/15/world/africa/15tunis.html", "nyt_tunisia"),
    ],
    
    # Academic/Analysis (Scholarly)
    "academic": [
        ("https://www.boundary2.org/2013/05/mohamed-salah-omris-original-essay-on-the-tunisian-revolution/", "boundary2_essay"),
        ("https://carnegieendowment.org/posts/2011/01/tunisia-ben-alis-fall?lang=en", "carnegie_analysis"),
    ],
    
    # PDFs (Reports, Academic Papers)
    "pdfs": [
        # These are direct PDF links - will download and extract
        ("https://www.hrw.org/sites/default/files/reports/tunisia0111webwcover_0.pdf", "hrw_tunisia_report"),
        # Note: Some PDFs may be behind access walls, script will skip those
    ],
}

def main():
    print("=" * 70)
    print("TUNISIAN REVOLUTION DATA SCRAPER - Extended Version")
    print("=" * 70)
    print(f"Save location: {os.path.abspath('revolution_data')}\n")
    
    # Try to import PyPDF2
    try:
        import PyPDF2
        pdf_support = True
        print("✓ PDF extraction enabled")
    except ImportError:
        pdf_support = False
        print("⚠ PyPDF2 not installed. PDFs will be saved but not extracted.")
        print("  Run: pip install PyPDF2")
    
    print("\n" + "=" * 70)
    
    total_success = 0
    total_attempted = 0
    
    # Process each category
    for category, urls in sources.items():
        print(f"\n📁 Category: {category.upper()}")
        print("-" * 70)
        
        for url, filename in urls:
            total_attempted += 1
            
            # Check if it's a PDF
            if url.endswith('.pdf') or 'pdf' in url.lower():
                if pdf_support:
                    if download_pdf(url, filename):
                        total_success += 1
                else:
                    print(f"⚠ Skipping PDF (no PyPDF2): {filename}")
            else:
                if scrape_article(url, filename):
                    total_success += 1
            
            time.sleep(2)  # Be polite
    
    print("\n" + "=" * 70)
    print(f"DOWNLOAD COMPLETE!")
    print(f"Success: {total_success}/{total_attempted} sources")
    print("=" * 70)
    
    # List all downloaded files
    files = sorted(os.listdir('revolution_data'))
    print(f"\n📊 Downloaded files ({len(files)}):\n")
    
    total_size = 0
    for f in files:
        filepath = os.path.join('revolution_data', f)
        size = os.path.getsize(filepath)
        total_size += size
        print(f"  {'📄' if f.endswith('.txt') else '📕'} {f:<50} {size:>10,} bytes")
    
    print(f"\n📦 Total data: {total_size:,} bytes ({total_size/1024:.1f} KB)")
    print(f"📂 Location: {os.path.abspath('revolution_data')}")
    
    # Data diversity summary
    print("\n" + "=" * 70)
    print("DATA DIVERSITY SUMMARY:")
    print("-" * 70)
    for category, urls in sources.items():
        print(f"  {category.capitalize():<15} : {len(urls)} sources")
    
    print("\n💡 NEXT STEPS:")
    print("  1. Add more Arabic sources manually (Al Jazeera Arabic, BBC Arabic)")
    print("  2. Search Google Scholar for: 'Tunisian Revolution 2011 filetype:pdf'")
    print("  3. Add testimonies from Nawaat.org")
    print("=" * 70)

if __name__ == "__main__":
    main()