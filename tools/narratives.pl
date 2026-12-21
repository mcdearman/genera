# Localized Narratives -> `image id <TAB> caption`, lightly cleaned (see
# src/Captions.idl). Usage:
#   perl tools/narratives.pl <available ids file, or -> < narratives.jsonl
# The ids file has one Open Images id per line (a header line is ignored);
# with `-`, every image is kept. Captions stay JSON-escaped, as the source
# has them, so they can be written into JSON again as they are.
use strict; use warnings;
my $avail = shift @ARGV // '-';
my %have; my $any = 0;
if ($avail ne '-') {
  open(my $f, '<', $avail) or die "available: $!";
  while (<$f>) { chomp; s/\r$//; $have{$_} = 1 } close $f;
  $any = 1;
}
while (<STDIN>) {
  next unless /"image_id": "([0-9a-f]+)".*?"caption": "((?:[^"\\]|\\.)*)"/;
  my ($id, $c) = ($1, $2);
  next if $any && !$have{$id};
  # Newlines and tabs become spaces; runs of space one.
  $c =~ s/\\[nrt]/ /g;
  $c =~ s/\s+/ /g; $c =~ s/^ //; $c =~ s/ $//;
  # The annotators' openings, "In this image we can see", say nothing about
  # the picture: dropped, and the rest starts with a capital.
  $c =~ s/^(?:Here,? )?(?:in|In|On|on) (?:this|the) (?:image|picture|photo|photograph|pic|frame)(?: we see| I see)?,? (?:we |I |i )?(?:can |could )?(?:see|observe|notice|find)(?: that)?,? ?//;
  $c =~ s/^(?:Here,? )?(?:in|In) (?:this|the) (?:image|picture|photo|photograph|pic),? (?=there (?:is|are|was|were) )//;
  $c =~ s/^(?:We|I|i) can (?:see|observe|notice)(?: that)? (?:in|on) (?:this|the) (?:image|picture|photo),? ?//;
  $c =~ s/^(?:This|It) is (?:a |the )?(?:picture|image|photo|photograph) of //;
  $c =~ s/ ([,.!?;:])/$1/g;
  $c =~ s/^([a-z])/\u$1/;
  $c .= '.' unless $c =~ /[.!?]$/;
  # Too short to describe anything.
  my $words = () = $c =~ /\S+/g;
  next if $words < 3;
  print "$id\t$c\n";
}
